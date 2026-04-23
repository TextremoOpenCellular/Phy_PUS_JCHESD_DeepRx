function [net, netParam] = hCreateDeepRx(inputSize, outputSize, options)
% hCreateDeepRx Create a DeepRx neural receiver network and summary
%   [NET, NETPARAM] = hCreateDeepRx(INPUTSIZE, OUTPUTSIZE, OPTIONS)
%   builds a fully convolutional DeepRx architecture (per Honkala et
%   al., TWC 2021), combining ResNet-v2 pre-activation residual blocks
%   with Xception-style depthwise-separable convolutions. The default
%   design includes 11 residual blocks with grouped-convolution depth
%   multiplier = 2. INPUTSIZE is the image input size [H W C],
%   OUTPUTSIZE sets the number of output channels. OPTIONS can override
%   Filters, Repetitions, Dilations, and InputNorm. Returns NET as a
%   dlnetwork ready for training and NETPARAM with layer counts.
%
%   References: [1] M. Honkala, D. Korpi, and J. M. J. Huttunen,
%   "DeepRx: Fully Convolutional Deep Learning Receiver," in IEEE
%   Transactions on Wireless Communications, vol. 20, no. 6, pp.
%   3925-3940, June 2021, doi: 10.1109/TWC.2021.3054520.
%
%   [2] He, K., Zhang, X., Ren, S., and Sun, J., "Identity Mappings in
%   Deep Residual Networks," in European Conference on Computer Vision,
%   pp. 630–645, Springer, 2016.
%
%   [3] F. Chollet, "Xception: Deep Learning with Depthwise Separable
%   Convolutions," in 2017 IEEE Conference on Computer Vision and
%   Pattern Recognition (CVPR), Honolulu, HI, USA, 2017, pp. 1800-1807,
%   doi: 10.1109/CVPR.2017.195.

%   Copyright 2024-2025 MathWorks, Inc.

    arguments
        inputSize
        outputSize
        options.Filters = [64, 128, 256, 128, 64]; % Number of filters in residual blocks
        options.Repetitions = [2, 2, 3, 2, 2];         % Number of repetitions of the residual blocks
        options.Dilations = [repmat([1, 1], 2, 1); repmat([2, 3], 3, 1); [3, 6]; repmat([2, 3], 3, 1); repmat([1, 1], 2, 1)]; % Dilation factors for convolutions
        options.InputNorm = 'zerocenter';            % Image input layer normalization
    end

    % -----------------------------------------------------
    % Parameter validation
    % -----------------------------------------------------
    assert(numel(options.Filters)==numel(options.Repetitions), "options.Filters and options.Repetitions must have the same size.")
    assert(sum(options.Repetitions)==size(options.Dilations, 1), "sum(options.Repetitions) and size(options.Dilations, 1) must match.")

    % -----------------------------------------------------
    % Initialize DeepRx summary
    % -----------------------------------------------------
    netParam = struct(idx=1, conv_sep=0, conv=0, relu=0, bn=0, pool=0, fc=0, add=0, shortcut=0, resblock=0);

    % -----------------------------------------------------
    % Generate the custom residual blocks based on the configuration
    % -----------------------------------------------------
    [net, netParam] = createDeepRxResidualBlocks(netParam, inputSize, outputSize, options);
    netParam.resblock = sum(options.Repetitions);
end

%% Local functions
function [dlnet, dlparam] = createDeepRxResidualBlocks(dlparam, inputSize, outputSize, options)
% createDeepRxResidualBlocks Generate fully convolutional deep learning
% receiver (DeepRx) residual blocks

% Extract options
    resFilters = options.Filters;
    resRepetitions = options.Repetitions;
    resDilation = options.Dilations;
    inputNorm = options.InputNorm;

    % -----------------------------------------------------
    % Step 1: Initial layers
    % -----------------------------------------------------
    dlparam = stepLayerCounter(dlparam, {'conv', 'bn', 'relu', 'pool'});

    lgraph = layerGraph();
    initialLayers = [imageInputLayer(inputSize, Normalization=inputNorm, Name='input')
                     convolution2dLayer(3, options.Filters(1), Stride=1, DilationFactor=[1, 1], Padding='same', Name='conv_In')];

    lgraph = addLayers(lgraph, initialLayers);

    % -----------------------------------------------------
    % Step 2: Generate residual blocks (intermediate layers)
    % -----------------------------------------------------
    didx = 1; % Dilation factor pointer
    for fidx = 1:length(resFilters)
        numFilters = resFilters(fidx);
        for repeat = 1:resRepetitions(fidx)
            mainPath = [];
            shortcutPath = [];
            dilation = resDilation(didx,:);

            % -----------------------------------------------------
            % Step 3: Create the main path
            % Reduce dimensions (use stride 2) if the block spans across
            % the feature map. Begin with the previous layer of the input
            % network.
            % -----------------------------------------------------
            if dlparam.idx == 1
                sourceNode = lgraph.Layers(end).Name;
            end

            % Stack main path layers
            isProjectionShortcut = (repeat == 1) && (dlparam.idx ~= 1);
            strideShortcut = 1;

            % Main path (bn -> relu -> convSep2d_3x3 -> conv2d_1x1 -> bn -> relu -> convSep2d_3x3 -> conv2d_1x1)
            for i = 1:2
                dlparam = stepLayerCounter(dlparam, {'bn', 'relu', 'conv_sep', 'conv'});

                % Use a stride of 2 for a new feature map block; otherwise,
                % use 1. Note that the dilation factor is omitted for 1x1
                % convolutions.
                mainPath = [mainPath
                            batchNormalizationLayer( ...
                    Name = ['bn_', num2str(dlparam.bn)])
                            reluLayer( ...
                    Name = ['relu_', num2str(dlparam.relu)])
                            groupedConvolution2dLayer(3, 2, 'channel-wise', ...
                                                      Stride = 1, DilationFactor = dilation, Padding = 'same', ...
                                                      Name = ['conv_sep_', num2str(dlparam.conv_sep)])
                            convolution2dLayer(1, numFilters, ...
                                               Stride = 1, Name = ['conv_', num2str(dlparam.conv)])]; %#ok<AGROW>

            end

            % -----------------------------------------------------
            % Step 4: Perform addition operation in the main path followed
            % by batch normalization
            % -----------------------------------------------------
            dlparam = stepLayerCounter(dlparam, {'add'});
            mainPath = [mainPath
                        additionLayer(2, Name=['add_', num2str(dlparam.add)])]; %#ok<AGROW>
            lgraph = addLayers(lgraph, mainPath); % Add mainPath

            % -----------------------------------------------------
            % Step 5: Interconnect the current and previous residual blocks
            % -----------------------------------------------------
            destNode = mainPath(1).Name;
            lgraph = connectLayers(lgraph, sourceNode, destNode);

            % -----------------------------------------------------
            % Step 6: Create the shortcut path
            % Use identity shortcut if the block spans across the feature
            % map; otherwise, use projection to reduce dimensions.
            %
            % Note that there is no batch normalization (BN) after the
            % convolution since the BN is applied after the addition and BN
            % is a linear operation at prediction time.
            % -----------------------------------------------------
            if isProjectionShortcut % Is projection shortcut?
                dlparam = stepLayerCounter(dlparam, {'shortcut'});
                shortcutPath = [shortcutPath
                                convolution2dLayer(1, numFilters, ...
                                                   Stride = strideShortcut, ...
                                                   Name = ['shortcut_conv_', num2str(dlparam.shortcut)])]; %#ok<AGROW>
                                                                                                           % Stride is 1 only in the initial projection shortcut

                lgraph = addLayers(lgraph, shortcutPath);
                lgraph = connectLayers(lgraph, mainPath(2).Name, shortcutPath(1).Name);
                lgraph = connectLayers(lgraph, shortcutPath(end).Name, [mainPath(end).Name '/in2']);
            else % Identity shortcut
                destNode = [mainPath(end).Name '/in2'];
                lgraph = connectLayers(lgraph, sourceNode, destNode);
            end

            % Parameter update
            sourceNode = mainPath(end).Name; % Store the last layer's name
            dlparam.idx = dlparam.idx + 1;   % Increment the loop index
            didx = didx + 1; % Increment the dilation factor index
        end
    end

    % -----------------------------------------------------
    % Step 7: Final layers
    % -----------------------------------------------------
    dlparam = stepLayerCounter(dlparam, {'bn', 'relu', 'conv'});
    finalLayers = [ ...
        batchNormalizationLayer( ...
        Name = ['bn_', num2str(dlparam.bn)])
        reluLayer( ...
        Name = ['relu_', num2str(dlparam.relu)])
        convolution2dLayer(1, outputSize, ...
                           Stride = 1, Name = 'conv_Out')];
    lgraph = addLayers(lgraph, finalLayers);
    lgraph = connectLayers(lgraph, mainPath(end).Name, finalLayers(1).Name);
    dlnet = dlnetwork(lgraph);
end

function input = stepLayerCounter(input, fieldNames)
% stepLayerCounter Increment the index of each field in a struct
% by one with every call.
    for i = 1:length(fieldNames)
        input.(fieldNames{i}) = input.(fieldNames{i}) + 1;
    end
end
