function ulschLLRs = hRecoverPUSCHConventional(simParameters, rxGrid, pusch, puschIndices, carrier, opts)
% hRecoverPUSCHConventional Decode a received PUSCH slot using a 5G receiver
%   ULSCHLLRS = hRecoverPUSCHConventional(SIMPARAMETERS, RXGRID, PUSCH,
%   PUSCHINDICES, PUSCHNONCODEBOOK, CARRIER, OPTS) performs channel
%   estimation (perfect from PATHGAINS/NOISE or DM-RS-based), extracts
%   PUSCH REs, MMSE-equalizes, decodes PUSCH, applies CSI weighting
%   (including transform deprecoding if enabled), and returns soft bits
%   ULSCHLLRS.

%   Copyright 2025 MathWorks, Inc.
    arguments
        simParameters
        rxGrid
        pusch
        puschIndices
        carrier
        opts.OFDMResponse = []
        opts.NVar = []
    end

    % Create PUSCH object configured for the non-codebook transmission
    % scheme, used for receiver operations that are performed with respect
    % to the PUSCH layers
    puschNonCodebook = pusch;
    puschNonCodebook.TransmissionScheme = 'nonCodebook';

    if simParameters.PerfectChannelEstimator
        % For perfect channel estimate, use the OFDM channel response
        % obtained from the channel
        estChannelGrid = opts.OFDMResponse;

        % Use the precalculated noise variance as the perfect noise
        % estimate
        noiseEst = opts.NVar;

        % Apply MIMO deprecoding to estChannelGrid to give an estimate
        % per transmission layer
        K = size(estChannelGrid, 1);
        estChannelGrid = reshape(estChannelGrid, K*carrier.SymbolsPerSlot*simParameters.NRxAnts, simParameters.NTxAnts);
        estChannelGrid = reshape(estChannelGrid, K, carrier.SymbolsPerSlot, simParameters.NRxAnts, []);
    else
        % Practical channel estimation between the received grid and
        % each transmission layer, using the PUSCH DM-RS for each layer
        % which are created by specifying the non-codebook transmission
        % scheme
        dmrsLayerSymbols = nrPUSCHDMRS(carrier, puschNonCodebook);
        dmrsLayerIndices = nrPUSCHDMRSIndices(carrier, puschNonCodebook);
        [estChannelGrid,noiseEst] = nrChannelEstimate(carrier, rxGrid, dmrsLayerIndices, dmrsLayerSymbols, 'CDMLengths', pusch.DMRS.CDMLengths);
    end

    % Extract PUSCH resource elements from the received grid
    [puschRx, puschHest] = nrExtractResources(puschIndices, rxGrid, estChannelGrid);

    % Equalization using MMSE
    [puschEq,csi] = nrEqualizeMMSE(puschRx, puschHest, noiseEst);

    % Decode PUSCH physical channel
    [ulschLLRs, rxSymbols] = nrPUSCHDecode(carrier, puschNonCodebook, puschEq, noiseEst);

    % Apply channel state information (CSI) produced by the equalizer,
    % including the effect of transform precoding if enabled
    if pusch.TransformPrecoding
        MSC = MRB * 12;
        csi = nrTransformDeprecode(csi, MRB) / sqrt(MSC);
        csi = repmat(csi((1:MSC:end).'), 1, MSC).';
        csi = reshape(csi, size(rxSymbols));
    end
    csi = nrLayerDemap(csi);
    Qm = length(ulschLLRs) / length(rxSymbols);
    csi = reshape(repmat(csi{1}.', Qm, 1), [], 1);
    ulschLLRs = ulschLLRs .* csi;
end
