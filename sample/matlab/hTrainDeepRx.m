function net = hTrainDeepRx(simParameters, net)
% hTrainDeepRx Train the DeepRx neural receiver for 5G NR PUSCH
%   NET = hTrainDeepRx(SIMPARAMETERS, NET) trains (or continues training) a
%   DeepRx network using on-the-fly simulated PUSCH batches. Supports GPU
%   execution and optional parallel workers for data generation, uses BCE
%   loss on extracted data REs, Adam updates, and periodic validation.
%   Displays/plots training progress and returns the updated network (NET).

%   Copyright 2024-2025 MathWorks, Inc.

    learnRate = simParameters.LearnRate; % learning rate
    displayTrainingProgress = true; % Show training and validation status
    plotTrainingProgress = true; % Plot training progress
    plotAdvancedParameters = false; % Plot advanced parameters in training progress
    updateTrainPlot = 10; % Update frequency for advanced parameters plot
    valFrequency = 50; % Validation frequency for advanced parameters plot
    numOutputArgs = nargout('hGeneratePUSCHTrainingBatch');

    % -----------------------------------------------------
    % Initialize the information display
    % -----------------------------------------------------
    fprintf('\n%s\n', repmat('_', 1, 40));
    fprintf('\nTraining the DeepRx network\n');
    fprintf('%s\n', repmat('_', 1, 40));
    fprintf('\n');

    % -----------------------------------------------------
    %  Setup hardware acceleration
    % -----------------------------------------------------
    if simParameters.UseParallel && canUseParallelPool
        currentPool = gcp;
        fprintf('- Training data generation: CPU acceleration on (%d) workers\n', currentPool.NumWorkers);

        % Number of futures that will be instantiated
        nFutures = currentPool.NumWorkers - 1;
    else
        fprintf('- Training data generation: Serial execution\n');
        currentPool = parallel.Pool.empty;

        % Number of futures that will be instantiated
        nFutures = 1;
    end

    if canUseGPU
        simParameters.GPUInfo = gpuDevice;
        simParameters.ExecutionEnvironment = 'GPU';
    else
        simParameters.ExecutionEnvironment = 'CPU';
    end
    fprintf('- Training environment: %s\n\n', simParameters.ExecutionEnvironment);

    % -----------------------------------------------------
    % Train the AI-based receiver network
    % -----------------------------------------------------
    % Queue training data to each worker for parallel processing
    if simParameters.UseParallel
        % Set numWorkers-1 background processes (futures) to generate training data
        futureTrain(1:nFutures) = parallel.FevalFuture;
        for i = 1:nFutures
            futureTrain(i) = parfeval(currentPool, @hGeneratePUSCHTrainingBatch, numOutputArgs, simParameters, Iteration=i, Mode="training");
        end

        % Final worker is associated to generate validation data
        futureVal = parfeval(currentPool, @hGeneratePUSCHTrainingBatch, numOutputArgs, simParameters, Iteration=i+1, Mode="validation");
    end

    % Initiate the training-validation loss vs iteration plot
    if plotTrainingProgress
        monitor = trainingProgressMonitor(Metrics=["TrainingLoss", "ValidationLoss"]);
        groupSubPlot(monitor, "Loss", ["TrainingLoss", "ValidationLoss"]);
        monitor.Info = ["LearningRate", "Iteration", "ExecutionEnvironment"];
        monitor.Status = "Running";
        monitor.XLabel = "Iteration";
        monitor.Progress = 0;
        updateInfo(monitor, ExecutionEnvironment=simParameters.ExecutionEnvironment);
        yscale(monitor, "Loss", "log");
    else
        monitor.Stop = false;
    end

    % Initialization of the training/validation loss plot
    if plotAdvancedParameters
        [t, values, pointsTrain, pointsValidate, lineTrain, lineValidate] = initializeTrainingPlot(updateTrainPlot);
        title(t, ['Training Progress - Learning Rate: ', num2str(learnRate)]);
    end

    % Initialize the network parameters
    numIterations = simParameters.NTrainSamples;
    iteration = 0;
    averageGrad = [];
    averageSqGrad = [];

    while iteration < numIterations && ~monitor.Stop

        % Increment the iteration number
        iteration = iteration + 1;

        % -----------------------------------------------------
        % Retrieve new training data
        % -----------------------------------------------------
        if simParameters.UseParallel
            % Assuming that the upcoming job is finished before fetched
            [completedIdx, X, T, simParameters] = fetchNext(futureTrain);

            % Schedule a new job in a finished worker
            futureTrain(completedIdx) = parfeval(currentPool, @hGeneratePUSCHTrainingBatch, numOutputArgs, simParameters, Iteration=iteration, Mode="training");
        else
            [X, T, simParameters] = hGeneratePUSCHTrainingBatch(simParameters, Iteration=iteration, Mode="training");
        end

        % -----------------------------------------------------
        % Evaluate the model gradients, state, and loss using dlfeval and the
        % modelLoss function and update the network state
        % -----------------------------------------------------
        [lossTrain, gradients, state] = dlfeval(@calculateModelLoss, "training", net, X, T, simParameters.Carrier, simParameters.PUSCH);
        net.State = state;

        % -----------------------------------------------------
        % Update the network parameters
        % -----------------------------------------------------
        [net, averageGrad, averageSqGrad] = adamupdate(net, gradients, averageGrad, averageSqGrad, iteration, learnRate);

        if plotTrainingProgress
            recordMetrics(monitor, iteration, TrainingLoss=lossTrain);
            updateInfo(monitor, LearningRate=learnRate, Iteration=string(iteration) + " of " + string(numIterations));
            monitor.Progress = 100 * iteration / numIterations;
        end

        % -----------------------------------------------------
        % Plot/Display training process
        % -----------------------------------------------------
        if plotAdvancedParameters
            idxValue = (mod(iteration, updateTrainPlot) ~= 0) * ...
                mod(iteration, updateTrainPlot) + ...
                (mod(iteration, updateTrainPlot) == 0) * ...
                updateTrainPlot;

            values.LossTrain(idxValue) = gather(extractdata(lossTrain));
            values.Channel(idxValue) = find(simParameters.ChannelTrain == simParameters.ChannelModel);
            values.SNRIn(idxValue) = simParameters.SNRIn;
            values.DelaySpread(idxValue) = simParameters.DelaySpread;
            values.MaximumDopplerShift(idxValue) = simParameters.MaximumDopplerShift;
            values.DMRSAdditionalPosition(idxValue) = simParameters.DMRSAdditionalPosition;
            values.DMRSConfigurationType(idxValue) = simParameters.DMRSConfigurationType;

            addpoints(lineTrain, iteration, lossTrain);
            drawnow;

            if ~mod(iteration, updateTrainPlot) % Update plot once per 100 iterations
                addPointsTrainingScatterPlot(true, pointsTrain, values, values.LossTrain); % Display the training status
                drawnow;
            end
        end
        if displayTrainingProgress
            fprintf(['(%6.2f%%) SNRIn: %+6.2f dB  |  Channel: %s  |  ' ...
                     'Delay Spread: %-7.2e  |  Doppler shift: %-6.2f | ' ...
                     'DMRS Add. Pos. / Config. Type: %d / %d'], ...
                    100 * iteration / numIterations, ...
                    simParameters.SNRIn, ...
                    simParameters.ChannelModel, ...
                    simParameters.DelaySpread, ...
                    simParameters.MaximumDopplerShift, ...
                    simParameters.DMRSAdditionalPosition, ...
                    simParameters.DMRSConfigurationType ...
                   );
        end
        if displayTrainingProgress
            fprintf(' | Training Loss: %.5E', lossTrain);
        end

        % -----------------------------------------------------
        % Validate the model in every valFrequency iterations
        % -----------------------------------------------------
        if ~mod(iteration, valFrequency)
            if simParameters.UseParallel
                [~, X, T, simParameters] = fetchNext(futureVal);
                futureVal = parfeval(currentPool, @hGeneratePUSCHTrainingBatch, numOutputArgs, simParameters, Iteration=iteration, Mode="validation");
            else
                [X, T, simParameters] = hGeneratePUSCHTrainingBatch(simParameters, Iteration=iteration, Mode="validation");
            end

            % -----------------------------------------------------
            % Calculate loss
            % -----------------------------------------------------
            lossVal = calculateModelLoss("validation", net, X, T, simParameters.Carrier, simParameters.PUSCH);

            % Visualize
            if plotTrainingProgress
                recordMetrics(monitor, iteration, ValidationLoss=lossVal);
            end

            if plotAdvancedParameters
                addpoints(lineValidate, iteration, lossVal)
                addPointsTrainingScatterPlot(false, pointsValidate, simParameters, lossVal);
            end

            if displayTrainingProgress
                fprintf(' | Validation Loss (%s): %.5E\n', ...
                        simParameters.ChannelModel, lossVal);
            end
        else
            fprintf('\n');
        end
    end
    % Training progress update
    monitor.Status = "Training stopped";
end

%% Local functions
function [loss, gradients, state] = calculateModelLoss(mode, net, X, T, carrier, pusch)
% Fetch the puschIndices for the resource element extraction
    [puschIndices, ~] = nrPUSCHIndices(carrier, pusch);

    if strcmp(mode, "training")
        % Forward data through network
        [L, state] = forward(net, X);
    elseif strcmp(mode, "validation")
        % Compute the network output
        [L, state] = predict(net, X);
    end

    % Extract data carrying resource elements
    LLR = nrExtractResources(double(puschIndices), L); % Cast puschIndices to double to bypass the dlarray support

    % Calculate binary cross-entropy (BCE) loss
    loss = crossentropy( ...
        sigmoid(LLR), T, ...
        DataFormat='SSB', ...
        ClassificationMode="multilabel", ...
        NormalizationFactor="all-elements");

    if strcmp(mode, "training")
        % Calculate gradients
        gradients = dlgradient(loss, net.Learnables);
    else % Validation
        gradients = [];
    end
end

function addPointsTrainingScatterPlot(isTrain, aLine, values, loss)
% Determine if training or validation
    if isTrain
        addpoints(aLine.Channel, values.Channel, loss)
    end
    addpoints(aLine.SNRIn, values.SNRIn, loss)
    addpoints(aLine.DelaySpread, values.DelaySpread, loss)
    addpoints(aLine.MaximumDopplerShift, values.MaximumDopplerShift, loss)
    addpoints(aLine.DMRSAdditionalPosition, values.DMRSAdditionalPosition, loss)
    addpoints(aLine.DMRSConfigurationType, values.DMRSConfigurationType, loss)
    drawnow
end

function [s, pointsTrain, pointsValidate] = initializeSubplot(varName, pointsTrain, pointsValidate)
    co = colororder;
    s = nexttile;
    s.YScale = 'log';
    pointsTrain.(varName) = animatedline(s, Marker='.', Color=co(1, :), LineStyle='none', LineWidth=1.5);
    pointsValidate.(varName) = animatedline(s, Marker='o', Color=co(2, :), LineStyle='none', LineWidth=1.5);
    ylabel(s, 'BCE Loss (per bit)');
    grid on;
end

function [t, values, pointsTrain, pointsValidate, lineTrain, lineValidate] = initializeTrainingPlot(dispFreq)
% Initialize the parameters set
    values = struct( ...
        SNRIn = zeros(dispFreq, 1), ...
        Channel = zeros(dispFreq, 1), ...
        DelaySpread = zeros(dispFreq, 1), ...
        MaximumDopplerShift = zeros(dispFreq, 1), ...
        DMRSAdditionalPosition = zeros(dispFreq, 1), ...
        DMRSConfigurationType = zeros(dispFreq, 1), ...
        LossTrain = zeros(dispFreq, 1));

    % Initialize the plot
    f = figure;
    f.Position = [350 -100 1000 650];
    set(f, 'Visible', 'on');
    t = tiledlayout(2, 6, "TileSpacing", "compact", "Padding", "compact");

    % --- SNRIn ---
    pointsTrain = [];
    pointsValidate = [];
    [s, pointsTrain, pointsValidate] = initializeSubplot("SNRIn", pointsTrain, pointsValidate);
    xlabel(s, 'SNRIn (dB)');
    legend(s, {'Training', 'Validation'}, 'Location', 'northoutside', 'Orientation', 'horizontal');
    drawnow;

    % --- Channel ---
    [s, pointsTrain, pointsValidate] = initializeSubplot("Channel", pointsTrain, pointsValidate);
    xlabel(s, 'Channel');
    xticks(1:6);
    xticklabels({'CDL-B', 'CDL-C', 'CDL-D', 'TDL-B', 'TDL-C', 'TDL-D'});
    drawnow;

    % --- Delay Spread ---
    [s, pointsTrain, pointsValidate] = initializeSubplot("DelaySpread", pointsTrain, pointsValidate);
    xlabel(s, 'Delay Spread');
    drawnow;

    % --- Maximum Doppler Shift ---
    [s, pointsTrain, pointsValidate] = initializeSubplot("MaximumDopplerShift", pointsTrain, pointsValidate);
    xlabel(s, 'Max Doppler Shift');
    drawnow;

    % --- DMRS Additional Position ---
    [s, pointsTrain, pointsValidate] = initializeSubplot("DMRSAdditionalPosition", pointsTrain, pointsValidate);
    xlabel(s, 'DMRS Add Pos');
    drawnow;

    % --- DMRS Configuration Type ---
    [s, pointsTrain, pointsValidate] = initializeSubplot("DMRSConfigurationType", pointsTrain, pointsValidate);
    xlabel(s, 'DMRS Config Type');
    drawnow;

    % --- Iteration Loss Curve ---
    s = nexttile([1 6]);
    s.YScale = 'log';
    lineTrain = animatedline(s, Marker='None', Color="#0072BD", LineStyle='-', LineWidth=1.5);
    lineValidate = animatedline(s, Marker='o', Color="#D95319", LineStyle='-', LineWidth=1.5);
    xlabel(s, 'Iterations');
    ylabel(s, 'BCE Loss (per bit)');
    legend(s, {'Training', 'Validation'},'Location', 'northoutside', 'Orientation', 'horizontal');
    grid on; drawnow;
end
