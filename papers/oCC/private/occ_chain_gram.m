function H = occ_chain_gram(A)
% Dense cross-products from a binary or row-normalized design.
% For moderately sparse designs in Octave, avoid creating a nearly full
% sparse product. Each tile fits in 8 MiB and uses up to 64 feature rows.
[n,d] = size(A);
if ~issparse(A) || d<128 || n>2^20 || nnz(A)<.032*numel(A) || ...
        ~exist('OCTAVE_VERSION','builtin')
    H = full(A'*A);
    return
end
T = A';
H = zeros(d,d);
width = min(64,floor(2^20/n));
for first=1:width:d
    idx = first:min(first+width-1,d);
    H(idx,:) = full(T(idx,:))*A;
end
end
