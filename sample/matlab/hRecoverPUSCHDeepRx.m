function ulschLLRs = hRecoverPUSCHDeepRx(simLocal, rxGrid, dmrsGrid, pusch, puschIndices, puschIndicesInfo, net)
% hRecoverPUSCHDeepRx Decode a received PUSCH slot using MATLAB DeepRx
%   ULSCHLLRS = hRecoverPUSCHDeepRx(SIMLOCAL, RXGRID, DMRSGRID, PUSCH,
%   PUSCHINDICES, PUSCHINDICESINFO, OPTS) builds DeepRx features by
%   stacking Re/Im of RXGRID, DMRSGRID, and a raw channel estimate,
%   runs a dlnetwork (OPTS.NET) to predict LLRs (GPU used if
%   available), extracts data-RE LLRs via PUSCHINDICES/INFO, reshapes
%   to a vector, and PUSCH-descrambles to return ULSCHLLRS.

%   Copyright 2025 MathWorks, Inc.

% Construct the features array
% X              : [F S 4*NRxAnts+2 NSlot] real-valued array
% rxGrid         : [F S NRxAnts] complex array
% dmrsGrid       : [F S 1] complex array
% rawChanEstGrid : [F S NRxAnts] complex array
    rawChanEstGrid = rxGrid .* conj(dmrsGrid);

    % Concatenate real and imaginary parts of the input arrays
    X = cat(3, ...
            real(rxGrid), imag(rxGrid), ...
            real(dmrsGrid), imag(dmrsGrid), ...
            real(rawChanEstGrid), imag(rawChanEstGrid) ...
           );

    % Predict LLRs using the input resource grids.
    %
    % If opts.Net is a dlnetwork object, predict LLRs using
    % the DeepRx network. This option will use a GPU for
    % predictions if GPU is available. It will output the LLRs
    % (L), which is a real-valued array with the last dimension
    % as batch L [F S NBits 1]
    if canUseGPU
        L = predict(net, gpuArray(dlarray(X, 'SSCB')));
    else
        L = predict(net, dlarray(X, 'SSCB'));
    end

    % Extract utilized LLR values
    Qm = puschIndicesInfo.G / puschIndicesInfo.Gd / pusch.NumLayers;

    % Note that the negation comes from the difference between
    % the LLR definition in `ldpcDecode` and BCE loss
    % functions, sigmoid(-LLR) = Prob(c = 1 | y), where c and y
    % are the LDPC-encoded codeword and channel output for the
    % codeword, respectively.
    extractedLLRs = nrExtractResources(double(puschIndices), -L(:, :, 1:Qm));
    ulschLLRs = reshape(gather(extractdata(extractedLLRs.')), [], 1);
    ulschLLRs = nrPUSCHDescramble(ulschLLRs, simLocal.PUSCH.NID, simLocal.PUSCH.RNTI, []);
end
