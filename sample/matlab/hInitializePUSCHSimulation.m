function puschParameters = hInitializePUSCHSimulation(simParameters, iteration)
% hInitializePUSCHSimulation Initialize UL-SCH → PUSCH simulation objects
%   PUSCHPARAMETERS = hInitializePUSCHSimulation(SIMPARAMETERS,
%   ITERATION) configures CDL/TDL channel (with reproducible RNG), sets
%   sample rate and MAXCHDELAY, creates UL-SCH encoder/decoder (HARQ
%   enabled per settings), copies scenario parameters
%   (SIMLOCAL/WAVEINFOLOCAL), prepares PUSCH and non-codebook variant
%   for RX, sets SNRDB, and initializes HARQENTITY with RV sequence.

%   Copyright 2025 MathWorks, Inc.
    arguments
        simParameters
        iteration
    end

    % -----------------------------------------------------
    % Get the baseband OFDM waveform parameters
    % -----------------------------------------------------
    puschParameters = struct();

    % Get information about the baseband waveform after OFDM modulation step
    waveformInfo = nrOFDMInfo(simParameters.Carrier);

    % Propagation Channel Model Construction
    % Create the channel model object for the simulation. Both CDL and TDL channel
    % models are supported.
    % Construct the CDL or TDL channel model object
    if contains(simParameters.DelayProfile, 'CDL', 'IgnoreCase', true)

        channel = nrCDLChannel; % CDL channel object

        % Swap transmit and receive sides as the default CDL channel is
        % configured for downlink transmissions.
        swapTransmitAndReceive(channel);

        % Turn the number of antennas into antenna panel array layouts
        channel.TransmitAntennaArray.Size = simParameters.TxAntennaSize;
        channel.ReceiveAntennaArray.Size = simParameters.RxAntennaSize;

        % SIMO link setup: One user terminal (UT) as the transmitter with a
        % single-polarized antenna, and a base station (BS) as the receiver
        % with a dual-polarized antenna array
        channel.TransmitAntennaArray.Element = 'isotropic';
        channel.ReceiveAntennaArray.Element = '38.901';
        channel.CarrierFrequency = simParameters.CarrierFrequency;
    else
        channel = nrTDLChannel; % TDL channel object

        % Configure the channel to automatically select a sample rate for
        % generating channel coefficients
        channel.PathGainSampleRate = 'auto';

        % Swap transmit and receive sides as the default TDL channel is
        % configured for downlink transmissions
        swapTransmitAndReceive(channel);

        % Set the channel geometry
        channel.NumTransmitAntennas = simParameters.NTxAnts;
        channel.NumReceiveAntennas = simParameters.NRxAnts;
    end

    % Assign simulation channel parameters and waveform sample rate to the
    % object, and specify OFDM channel response as the channel response output
    % so that perfect channel estimate is calculated while filtering the signal
    channel.DelayProfile = simParameters.DelayProfile;
    channel.DelaySpread = simParameters.DelaySpread;
    channel.MaximumDopplerShift = simParameters.MaximumDopplerShift;
    channel.SampleRate = waveformInfo.SampleRate;
    channel.ChannelResponseOutput = 'ofdm-response';

    % -----------------------------------------------------
    % Reproducibility
    % -----------------------------------------------------
    if simParameters.TrainNow
        channel.RandomStream = 'Global stream';
    else
        % Reset the channel for each SNR point in testing so that each SNR
        % point will experience the same channel realization during
        % simulation
        reset(channel);
    end

    % Ensure repeatability using the random stream. Set the same generators
    % and transforms on the CPU for reproducibility
    sc = RandStream('Threefry', 'Seed', iteration);
    RandStream.setGlobalStream(sc);

    % Get the maximum number of delayed samples by a channel multipath
    % component. This is calculated from the channel path with the largest
    % delay and the implementation delay of the channel filter. This is
    % required later to flush the channel filter to obtain the received signal.
    chInfo = info(channel);
    maxChDelay = chInfo.MaximumChannelDelay;

    % Set up redundancy version (RV) sequence for all HARQ processes
    if simParameters.PUSCHExtension.EnableHARQ
        % From PUSCH demodulation requirements in RAN WG4 meeting #88bis (R4-1814062)
        rvSeq = [0 2 3 1];
    else
        % HARQ disabled - single transmission with RV=0, no retransmissions
        rvSeq = 0;
    end

    % -----------------------------------------------------
    % Create UL-SCH encoder System object to perform transport channel encoding
    % -----------------------------------------------------
    encodeULSCH = nrULSCH;
    encodeULSCH.MultipleHARQProcesses = true;
    encodeULSCH.TargetCodeRate = simParameters.PUSCHExtension.TargetCodeRate;

    % -----------------------------------------------------
    % Create UL-SCH decoder System object to perform transport channel
    % decoding Use layered belief propagation for LDPC decoding, with half
    % the number of iterations as compared to the default for belief
    % propagation decoding
    % -----------------------------------------------------
    decodeULSCH = nrULSCHDecoder;
    decodeULSCH.MultipleHARQProcesses = true;
    decodeULSCH.TargetCodeRate = simParameters.PUSCHExtension.TargetCodeRate;
    decodeULSCH.LDPCDecodingAlgorithm = simParameters.PUSCHExtension.LDPCDecodingAlgorithm;
    decodeULSCH.MaximumLDPCIterationCount = simParameters.PUSCHExtension.MaximumLDPCIterationCount;

    % Take copies of channel-level parameters to simplify subsequent
    % parameter referencing
    carrier = simParameters.Carrier;
    pusch = simParameters.PUSCH;
    reset(decodeULSCH);        % Reset decoder at the start of each SNR point

    % Prepare simulation for new SNR point
    SNRdB = simParameters.SNRIn;

    % Specify the fixed order in which we cycle through the HARQ process
    % IDs
    harqSequence = 0:simParameters.PUSCHExtension.NHARQProcesses-1;

    % Initialize the state of all HARQ processes
    harqEntity = HARQEntity(harqSequence,rvSeq);

    % -----------------------------------------------------
    % Store the parameters in a struct to keep the function signature tidy
    % -----------------------------------------------------
    puschParameters.Channel = channel;
    puschParameters.Carrier = carrier;
    puschParameters.PUSCH = pusch;
    puschParameters.HARQEntity = harqEntity;
    puschParameters.EncodeULSCH = encodeULSCH;
    puschParameters.DecodeULSCH = decodeULSCH;
    puschParameters.MaxChDelay = maxChDelay;
    puschParameters.SNRdB = SNRdB;
    puschParameters.WaveformInfo = waveformInfo;
end
