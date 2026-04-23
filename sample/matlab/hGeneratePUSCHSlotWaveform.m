function [txWaveform, puschTx] = hGeneratePUSCHSlotWaveform(simParameters, puschTx, carrier, pusch, harqEntity, encodeULSCH, decodeULSCH)
% hGeneratePUSCHSlotWaveform Generate a single-slot PUSCH transmit waveform
%   [TXWAVEFORM, PUSCHTX] = hGeneratePUSCHSlotWaveform(SIMPARAMETERS,
%   PUSCHTX, CARRIER, PUSCH, HARQENTITY, ENCODEULSCH, DECODEULSCH) updates
%   CARRIER, derives PUSCH indices and UL-SCH TBS, performs HARQ processing
%   (new-data TB creation, optional soft-buffer reset), encodes UL-SCH,
%   modulates PUSCH and DM-RS, maps to the slot grid, and OFDM modulates to
%   produce TXWAVEFORM.

%   Copyright 2025 MathWorks, Inc.

    % Calculate the transport block size for the transmission in the
    % slot Obtain PUSCH indices and related information
    [puschIndices, puschIndicesInfo] = nrPUSCHIndices(carrier, pusch);
    % Determine the number of resource blocks
    MRB = numel(pusch.PRBSet);
    % Calculate the transport block size based on modulation, layers,
    % and other parameters
    trBlkSize = nrTBS(pusch.Modulation, pusch.NumLayers, MRB, puschIndicesInfo.NREPerPRB, encodeULSCH.TargetCodeRate, 0);

    % HARQ processing
    % If new data is available for the current process, create a new UL-SCH transport block
    if harqEntity.NewData
        % Generate a random transport block
        trBlk = randi([0 1], trBlkSize, 1, "int8");
        % Set the transport block for encoding
        setTransportBlock(encodeULSCH, trBlk, harqEntity.HARQProcessID);
        % If new data due to previous RV sequence timeout, flush
        % decoder soft buffer explicitly
        if harqEntity.SequenceTimeout
            resetSoftBuffer(decodeULSCH, harqEntity.HARQProcessID);
        end
        puschTx.TrBlk = trBlk;
    end

    % Encode the UL-SCH transport block
    codedTrBlock = encodeULSCH(pusch.Modulation,pusch.NumLayers, ...
                                puschIndicesInfo.G,harqEntity.RedundancyVersion,harqEntity.HARQProcessID);

    % Create resource grids for a slot
    puschGrid = nrResourceGrid(carrier, simParameters.NTxAnts);
    dmrsGrid = nrResourceGrid(carrier, pusch.NumLayers);

    % PUSCH modulation, including codebook-based MIMO precoding if
    % TxScheme = 'codebook'
    puschSymbols = nrPUSCH(carrier, pusch, codedTrBlock);

    % Map PUSCH symbols to the resource grid
    [~, puschAntIndices] = nrExtractResources(puschIndices, puschGrid);
    puschGrid(puschAntIndices) = puschSymbols;

    % Implementation-specific PUSCH DM-RS MIMO precoding and mapping
    dmrsSymbols = nrPUSCHDMRS(carrier, pusch);
    dmrsIndices = nrPUSCHDMRSIndices(carrier, pusch);
    for p = 1:size(dmrsSymbols, 2)
        [~, dmrsAntIndices] = nrExtractResources(dmrsIndices(:, p), puschGrid);
        puschGrid(dmrsAntIndices) = puschGrid(dmrsAntIndices) + dmrsSymbols(:, p);
    end
    dmrsGrid(dmrsIndices) = dmrsSymbols;

    % OFDM modulation
    txWaveform = nrOFDMModulate(carrier, puschGrid);

    % Save the parameters into a single parameter for API simplicity
    puschTx.TxWaveform = txWaveform;
    puschTx.DMRSGrid = dmrsGrid;
    puschTx.DMRSSymbols = dmrsSymbols;
    puschTx.DMRSIndices = dmrsIndices;
    puschTx.CodedTrBlock = codedTrBlock;
    puschTx.PUSCHIndicesInfo = puschIndicesInfo;
    puschTx.PUSCHIndices = puschIndices;
    puschTx.TrBlkSize = trBlkSize;
end
