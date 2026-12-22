function score = occ_mi(X,Y,centered)
%OCC_MI Pairwise empirical I(X_i;Y_j) in bits for ternary X and binary Y.
% Accumulate the conditional entropy of every label with count lookups.
n = size(Y,1);
h = (0:n)'.*log2(max(1,(0:n)'));
s = full(sum(Y,1));
if nargin==3
    % With a cached binary covariance block, undo centering and restore
    % integer counts. No additional sparse matrix product is required.
    nb = full(sum(X,1))';
    by = round(full(centered)+nb*(s/n));
    loss = entropy_sum(h,nb,by) + entropy_sum(h,n-nb,s-by);
elseif min(X(:))<0
    B = double(X==1);
    C = double(X==-1);
    nb = full(sum(B,1))';
    nc = full(sum(C,1))';
    by = full(B'*Y);
    cy = full(C'*Y);
    loss = entropy_sum(h,nb,by) + entropy_sum(h,nc,cy) ...
        + entropy_sum(h,n-nb-nc,s-by-cy);
else
    nb = full(sum(X,1))';
    by = full(X'*Y);
    loss = entropy_sum(h,nb,by) + entropy_sum(h,n-nb,s-by);
end
score = max(0,(entropy_sum(h,n,s)-loss)/n);
end

function f = entropy_sum(h,a,b)
% Each entry is the sample count times the binary conditional entropy.
f = reshape(h(a+1),size(a)) - reshape(h(b+1),size(b)) ...
    - reshape(h(a-b+1),size(b));
end
