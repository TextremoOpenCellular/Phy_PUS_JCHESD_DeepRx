function [X, T, simParameters] = hGeneratePUSCHTrainingBatch(simParameters, opts)
% hGeneratePUSCHTrainingBatch Generate PUSCH features/labels via simulation
%   [X,T,SIMPARAMETERS] = hGeneratePUSCHTrainingBatch(SIMPARAMETERS,
%   RANDPARAMETERS, OPTS) selects scenario parameters from the
%   specified training/validation random ranges, then runs a UL-SCH →
%   PUSCH → channel → OFDM demodulation chain to produce a training
%   batch for an AI receiver. For each slot, it forms:
%     - X by stacking Re/Im of the received grid, the DM-RS grid, and a
%     raw
%       channel estimate
%     - T from the PUSCH-scrambled coded bits mapped to data REs
%   Returns:
%     - X of size [F S (4*NRx+2) NSlots], single; cast to dlarray and
%     moved
%       to GPU if available
%     - T of size [Gd NBits NSlots], single
%   SIMPARAMETERS is updated in-place to reflect the selected scenario.

%   Copyright 2025 MathWorks, Inc.

    arguments
        simParameters
        opts.Iteration = 1  % iteration index
        opts.Net = [] % neural network
        opts.Mode = [] % simulation mode
    end

    % -----------------------------------------------------
    % Overwrite additional simulation parameters based on the current
    % configuration
    % -----------------------------------------------------
    simParameters = hConfigureSimulationParameters(simParameters);

    % -----------------------------------------------------
    % Randomized parameter selection
    % -----------------------------------------------------
    if strcmp(opts.Mode, "training")
        simParameters.ChannelModel = simParameters.ChannelTrain(randi(numel(simParameters.ChannelTrain)));
    elseif strcmp(opts.Mode, "validation")
        simParameters.ChannelModel = simParameters.ChannelValidate(randi(numel(simParameters.ChannelValidate)));
    end

    simParameters.DelaySpread = ...
        rand * (max(simParameters.DelaySpreadLimits) - min(simParameters.DelaySpreadLimits)) + ...
        min(simParameters.DelaySpreadLimits);

    simParameters.MaximumDopplerShift = ...
        rand * (max(simParameters.MaximumDopplerShiftLimits) - min(simParameters.MaximumDopplerShiftLimits)) + ...
        min(simParameters.MaximumDopplerShiftLimits);

    simParameters.SNRIn = ...
        rand * (max(simParameters.SNRInLimits) - min(simParameters.SNRInLimits)) + ...
        min(simParameters.SNRInLimits);

    simParameters.DMRSAdditionalPosition = ...
        randi([min(simParameters.DMRSAdditionalPositionLimits), ...
               max(simParameters.DMRSAdditionalPositionLimits)]);

    simParameters.DMRSConfigurationType = ...
        randi([min(simParameters.DMRSConfigurationTypeLimits), ...
               max(simParameters.DMRSConfigurationTypeLimits)]);

    % -----------------------------------------------------
    % Additional simulation parameters
    % -----------------------------------------------------
    simParameters.PUSCHExtension.EnableHARQ = false; % Disable retransmissions for each process, using RV sequence [0,2,3,1]
    simParameters.PUSCHExtension.NHARQProcesses = 1; % Number of parallel HARQ processes to use
    simParameters.PerfectChannelEstimator = false; % Practical channel estimation during training
    simParameters.PUSCH.DMRS.DMRSAdditionalPosition = simParameters.DMRSAdditionalPosition; % Additional DM-RS symbol positions (max range 0...3)
    simParameters.PUSCH.DMRS.DMRSConfigurationType = simParameters.DMRSConfigurationType;  % DM-RS configuration type (1,2)
    simParameters.DelayProfile = simParameters.ChannelModel;
    NSlots = simParameters.NFrames*simParameters.Carrier.SlotsPerFrame;

    % -----------------------------------------------------
    % Preallocate the output parameters for memory efficiency
    % -----------------------------------------------------
    X = zeros([simParameters.InputSize NSlots], 'single');
    [~, tmpPUSCHIndicesInfo] = nrPUSCHIndices(simParameters.Carrier, simParameters.PUSCH);
    T = zeros(tmpPUSCHIndicesInfo.Gd, simParameters.NBits, NSlots, 'single');

    % -----------------------------------------------------
    % End-to-end UL-PUSCH simulation for training/testing
    % -----------------------------------------------------
    puschParameters = hInitializePUSCHSimulation(simParameters, opts.Iteration);
    channel = puschParameters.Channel;
    carrier = puschParameters.Carrier;
    pusch = puschParameters.PUSCH;
    harqEntity = puschParameters.HARQEntity;
    encodeULSCH = puschParameters.EncodeULSCH;
    decodeULSCH = puschParameters.DecodeULSCH;
    maxChDelay = puschParameters.MaxChDelay;
    SNRdB = puschParameters.SNRdB;
    waveformInfo = puschParameters.WaveformInfo;

    % Calculate SNR
    SNR = 10^(SNRdB/10);
    N0 = 1/sqrt(simParameters.NRxAnts * double(waveformInfo.Nfft) * SNR);

    for nslot = 0:NSlots-1
        % Reset the channel for each slot during training to capture diverse
        % channel realizations
        reset(channel);

        % Update the carrier slot number for the new slot
        carrier.NSlot = nslot;

        % Generate the PUSCH TX waveform
        puschTx = struct(); % reset per slot since HARQ in training is not supported
        [txWaveform, puschTx] = hGeneratePUSCHSlotWaveform(simParameters, puschTx, carrier, pusch, harqEntity, encodeULSCH, decodeULSCH);
        dmrsGrid = puschTx.DMRSGrid;
        codedTrBlock = puschTx.CodedTrBlock;
        puschIndicesInfo = puschTx.PUSCHIndicesInfo;

        % Pass data through channel model. Append zeros at the end of the
        % transmitted waveform to flush channel content. These zeros take
        % into account any delay introduced in the channel. This is a mix
        % of multipath delay and implementation delay. This value may
        % change depending on the sampling rate, delay profile, and delay
        % spread. The channel model also returns the OFDM channel response
        % and timing offset for the specified carrier
        txWaveform = [txWaveform; zeros(maxChDelay, size(txWaveform,2))]; %#ok<AGROW>
        [rxWaveform, ~, timingOffset] = channel(txWaveform, carrier);

        % Add AWGN to the received time domain waveform
        noise = N0*randn(size(rxWaveform), "like", rxWaveform);
        rxWaveform = rxWaveform + noise;

        % Perfect synchronization, use the timing offset obtained
        % from the channel
        rxWaveform = rxWaveform(1+timingOffset:end, :);

        % Perform OFDM demodulation
        rxGrid = nrOFDMDemodulate(carrier, rxWaveform);

        % Construct the features array
        % X              : [F S 4*NRxAnts+2 NSlot] real-valued array
        % rxGrid         : [F S NRxAnts] complex array
        % dmrsGrid       : [F S 1] complex array
        % rawChanEstGrid : [F S NRxAnts] complex array
        rawChanEstGrid = rxGrid .* conj(dmrsGrid);

        % Concatenate real and imaginary parts of the input arrays
        X(:, :, :, nslot + 1) = cat(3, ...
                                    real(rxGrid), imag(rxGrid), ...
                                    real(dmrsGrid), imag(dmrsGrid), ...
                                    real(rawChanEstGrid), imag(rawChanEstGrid) ...
                                   );

        % Construct labels array
        % T : [F S NBits] binary array
        Qm = puschIndicesInfo.G / puschIndicesInfo.Gd / pusch.NumLayers;
        scrambled = nrPUSCHScramble(codedTrBlock, simParameters.PUSCH.NID, simParameters.PUSCH.RNTI, []);
        T(:, :, nslot+1) = reshape(scrambled, Qm, []).';

        % Cast dlarray for training
        X = dlarray(X, 'SSCB');
        T = dlarray(T, 'SSB');

        % Cast gpuArray for GPU acceleration
        if canUseGPU
            X = gpuArray(X);
            T = gpuArray(T);
        end
    end

end
