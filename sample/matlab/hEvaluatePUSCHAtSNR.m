function results = hEvaluatePUSCHAtSNR(simParameters, opts)
% hEvaluatePUSCHAtSNR Evaluate a single PUSCH SNR point
%   RESULTS = hEvaluatePUSCHAtSNR(SIMPARAMETERS, OPTS) configures the
%   scenario for a given SNR, initializes channel/UL-SCH/PUSCH objects,
%   runs an end-to-end slot loop with OFDM, channel, AWGN, perfect
%   sync, and PUSCH recovery using either DeepRx (MATLAB or PyTorch) or
%   a conventional receiver, decodes UL-SCH, updates HARQ statistics,
%   and returns RESULTS with BLER/BER and throughput metrics for the
%   SNR point.

%   Copyright 2025 MathWorks, Inc.

    arguments
        simParameters
        opts.Iteration = 1  % default iteration index
        opts.Net = [] % neural network
    end

    % Determine the type of receiver: AI-native or conventional
    if isempty(opts.Net)
        opts.UseDeepRx = false;
    else % AI-native
        opts.UseDeepRx = true;

        % Determine the type of DeepRx: PyTorch or dlnetwork
        if strcmp(opts.Net, "py.deeprx_model.DeepRx")
            % PyTorch based AI-native receiver
            opts.UseTorch = true;
            opts.Net = hCreateTorchDeepRx(simParameters);
        elseif isa(opts.Net, "dlnetwork")
            % Deep learning toolbox based AI-native receiver
            opts.UseTorch = false;
        else
            error("Unknown neural network type.")
        end
    end

    % -----------------------------------------------------
    % Overwrite additional simulation parameters based on the current
    % configuration
    % -----------------------------------------------------
    simParameters = hConfigureSimulationParameters(simParameters);

    % -----------------------------------------------------
    % Additional parameters based on the simulation mode
    % -----------------------------------------------------
    simParameters.PUSCHExtension.EnableHARQ = false; % Disable retransmissions for each process, using RV sequence [0,2,3,1]
    simParameters.PUSCHExtension.NHARQProcesses = 1; % Number of parallel HARQ processes to use
    simParameters.PUSCH.DMRS.DMRSAdditionalPosition = simParameters.DMRSAdditionalPosition; % Additional DM-RS symbol positions (max range 0...3)
    simParameters.PUSCH.DMRS.DMRSConfigurationType = simParameters.DMRSConfigurationType; % DM-RS configuration type (1,2)
    simParameters.DelayProfile = simParameters.ChannelModel;
    NSlots = simParameters.NFrames*simParameters.Carrier.SlotsPerFrame;

    % -----------------------------------------------------
    % Preallocate the output parameters for memory efficiency
    % -----------------------------------------------------
    puschTx = struct(); % reset only per SNR point since HARQ in inference is supported
    totalTrBlk = 0;
    totalCodedTrBlk = 0;
    numBlockErrors = 0;
    numUncodedErrors = 0;
    numCodedErrors = 0;
    simThroughput = 0;

    % -----------------------------------------------------
    % End-to-end UL-PUSCH simulation for training/testing
    % -----------------------------------------------------
    puschParameters = hInitializePUSCHSimulation(simParameters, opts.Iteration);
    channel = puschParameters.Channel;
    carrier = puschParameters.Carrier;
    pusch = puschParameters.PUSCH;
    harqEntity = puschParameters.HARQEntity;
    encodeULSCH = puschParameters.EncodeULSCH;
    maxChDelay = puschParameters.MaxChDelay;
    SNRdB = puschParameters.SNRdB;
    waveinfoLocal = puschParameters.WaveformInfo;
    decodeULSCH = puschParameters.DecodeULSCH;
    decodeULSCH.reset(); % Reset decoder at the start of each SNR point

    % Calculate SNR
    SNR = 10^(SNRdB/10);
    N0 = 1/sqrt(simParameters.NRxAnts * double(waveinfoLocal.Nfft) * SNR);
    nVar = N0^2*double(waveinfoLocal.Nfft);

    for nslot = 0:NSlots-1
        % Update the carrier slot number for the new slot
        carrier.NSlot = nslot;
        [txWaveform, puschTx] = hGeneratePUSCHSlotWaveform(simParameters, puschTx, carrier, pusch, harqEntity, encodeULSCH, decodeULSCH);
        dmrsGrid = puschTx.DMRSGrid;
        codedTrBlock = puschTx.CodedTrBlock;
        puschIndicesInfo = puschTx.PUSCHIndicesInfo;
        puschIndices = puschTx.PUSCHIndices;
        trBlkSize = puschTx.TrBlkSize;
        trBlk = puschTx.TrBlk;

        % Pass data through channel model. Append zeros at the end of the
        % transmitted waveform to flush channel content. These zeros take
        % into account any delay introduced in the channel. This is a mix
        % of multipath delay and implementation delay. This value may
        % change depending on the sampling rate, delay profile, and delay
        % spread. The channel model also returns the OFDM channel response
        % and timing offset for the specified carrier
        txWaveform = [txWaveform; zeros(maxChDelay,size(txWaveform, 2))]; %#ok<AGROW>
        [rxWaveform, ofdmResponse, timingOffset] = channel(txWaveform, carrier);

        % Add AWGN to the received time domain waveform
        noise = N0*randn(size(rxWaveform), "like", rxWaveform);
        rxWaveform = rxWaveform + noise;

        % Perfect synchronization, use the timing offset obtained
        % from the channel
        rxWaveform = rxWaveform(1+timingOffset:end, :);

        % Perform OFDM demodulation on the received data to recreate the
        % resource grid, including padding in the event that practical
        % synchronization results in an incomplete slot being demodulated
        rxGrid = nrOFDMDemodulate(carrier, rxWaveform);

        % Decode PUSCH and UL-SCH
        if opts.UseDeepRx
            if opts.UseTorch
                ulschLLRs = hRecoverPUSCHTorchDeepRx(simParameters, rxGrid, dmrsGrid, pusch, puschIndices, puschIndicesInfo, opts.Net);
            else
                ulschLLRs = hRecoverPUSCHDeepRx(simParameters, rxGrid, dmrsGrid, pusch, puschIndices, puschIndicesInfo, opts.Net);
            end
        else % conventional Rx
            ulschLLRs = hRecoverPUSCHConventional(simParameters, rxGrid, pusch, puschIndices, carrier, OFDMResponse=ofdmResponse, NVar=nVar);
        end

        % Decode the UL-SCH transport channel
        decodeULSCH.TransportBlockLength = trBlkSize;
        [decbits,blkerr] = decodeULSCH(ulschLLRs, pusch.Modulation, pusch.NumLayers, harqEntity.RedundancyVersion, harqEntity.HARQProcessID);
        
        % % Decode the UL-SCH transport channel
        % decodeULSCH.TransportBlockLength = trBlkSize;
        % [decbits, blkerr] = decodeULSCH(ulschLLRs, pusch.Modulation, pusch.NumLayers, harqEntity.RedundancyVersion, harqEntity.HARQProcessID);

        % Update current process with CRC error and advance to next process
        updateAndAdvance(harqEntity, blkerr, trBlkSize, puschIndicesInfo.G);

        % Store values to calculate throughput for the conventional
        % receiver
        totalTrBlk = totalTrBlk + trBlkSize;
        totalCodedTrBlk = totalCodedTrBlk + length(codedTrBlock);
        numBlockErrors = numBlockErrors + blkerr;
        numUncodedErrors = numUncodedErrors + sum(xor(ulschLLRs <= 0, codedTrBlock));
        numCodedErrors = numCodedErrors + sum(xor(decbits, trBlk));
        simThroughput = simThroughput + (~blkerr * trBlkSize);
    end

    % -----------------------------------------------------
    % Keep various results in a struct in testing mode
    % -----------------------------------------------------
    % Please note that the HARQ is disabled by default and coded BER won't
    % produce meaningful results if HARQ is enabled manually

    % Calculate Block Error Rate (BLER)
    results.BLER = numBlockErrors / NSlots;

    % Calculate Uncoded Bit Error Rate (BER)
    results.UncodedBER = numUncodedErrors / totalCodedTrBlk;

    % Calculate Coded BER
    results.CodedBER = numCodedErrors / totalTrBlk;

    % Calculate the simulated throughput
    results.SimThroughput = simThroughput;

    % Calculate the maximum throughput
    results.MaxThroughput = totalTrBlk;

    % Calculate the percentage throughput
    results.PercThroughput = 100 * simThroughput / totalTrBlk;

    % Record all results for each SNR point
    results.SNRIn = simParameters.SNRIn;
end
