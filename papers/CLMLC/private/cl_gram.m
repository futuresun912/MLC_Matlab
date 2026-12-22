function G = cl_gram(X,ordered,adaptive)
%CL_GRAM Build the dense column Gram without a sparse Gram intermediate.
% For moderately populated columns in Octave, the conventional sparse
% product spends most of its time indexing an almost full output.
% Materialize at most 64 rows and 8 MiB of the transposed design per
% tile. Only evaluate the diagonal and one block triangle. The mirrored
% entries have identical real dot products, in training row order.
if nargin<3, adaptive=false; end
if nargin<2, ordered=false; end
[n,d] = size(X);
% In a wide design the dual Gram compares training rows. Even at
% lower input densities many rows overlap, making sparse indexing costly.
cutoff = .03;
if adaptive && n>=d && n<=4*d, cutoff = .008; end
if ~issparse(X) || d<128 || n>2^20 || n==0 || nnz(X)<cutoff*numel(X) || ...
        ~exist('OCTAVE_VERSION','builtin')
    G = full(X'*X);
    return
end
if ordered
    % Sparse columns on the right are reused in successive tiles. Process
    % high-occupancy columns first so they are retired early. Column
    % permutation does not alter the row order in any inner product.
    [~,idx] = sort(full(sum(spones(X),1)),'descend');
    X = X(:,idx);
    [~,back] = sort(idx);
else
    T = X';
end
G = zeros(d,d);
width = min(64,floor(2^20/n));
for first=1:width:d
    last = min(d,first+width-1);
    idx = first:last;
    if ordered
        G(idx,first:d) = full(X(:,idx)')*X(:,first:d);
    else
        G(idx,first:d) = full(T(idx,:))*X(:,first:d);
    end
    G(last+1:d,idx) = G(idx,last+1:d)';
end
if ordered, G = G(back,back); end
end
