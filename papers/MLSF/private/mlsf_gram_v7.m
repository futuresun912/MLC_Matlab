function G = mlsf_gram_v7(X)
%MLSF_GRAM_V7 Adapt the masked Gram product to the observed occupancy.
% In Octave, a moderately populated sparse product may cost more than
% a dense symmetric rank-k update. Bound this dense input at 48 MiB.
% Keep native multiplication on MATLAB and for already dense designs.
[n,d] = size(X);
if ~issparse(X) || ~exist('OCTAVE_VERSION','builtin') || d<128
    G = full(X'*X);
    return
end
density = nnz(X)/numel(X);
if density>=.05 && numel(X)<=6*2^20
    X = full(X);
    G = X'*X;
elseif density>=.03 && n<=2^20
    % Multiply dense panels by the least populated sparse columns
    % first. Each successive panel reuses the opposite triangle.
    [~,order] = sort(full(sum(spones(X),1)));
    A = X(:,order);
    % Select contiguous sparse columns before transposing each panel.
    % This avoids repeatedly gathering rows of the full sparse transpose.
    G = zeros(d,d);
    width = min(96,floor(2^20/n));
    for first=1:width:d
        last = min(first+width-1,d);
        idx = first:last;
        G(idx,1:last) = full(A(:,idx)')*A(:,1:last);
        G(1:first-1,idx) = G(idx,1:first-1)';
    end
    [~,back] = sort(order);
    G = G(back,back);
else
    G = full(X'*X);
end
end
