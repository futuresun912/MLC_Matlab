function score = occ_cmi(X,t,S)
%OCC_CMI Matrix of empirical I(t;S_j|X_i) for a binary target in bits.
% Each X/S column has values in {-1,0,1}. Encode only nonzero states so
% rare positive labels stay sparse, then reconstruct the zero-state counts.
n = size(X,1);
p = size(X,2);
% With two arguments the candidate and conditioning sets coincide.
% Reuse the expanded ternary indicators for this common case.
X = indicators(X);
if nargin < 3
    q = p;
    S = X;
else
    q = size(S,2);
    S = indicators(S);
end
pos = find(t);
h = (0:n)'.*log2(max(1,(0:n)'));
[a,c] = counts(X,S,p,q);
[b,d] = counts(X(pos,:),S(pos,:),p,q);
hx = conditional(h,a,b,p,1);
hxs = conditional(h,c,d,p,q);
score = max(0,(hx-hxs)/n);
end

function B = indicators(A)
if min(A(:))<0
    B = double([A==1 A==-1]);
else
    B = double(A);
end
end

function [a,c] = counts(X,S,p,q)
x = full(sum(X,1))';
s = full(sum(S,1));
c = full(X'*S);
% Complete the row block for X = 0 and then the column block for S = 0.
a = [x; size(X,1)-sum(reshape(x,p,[]),2)];
c = [c; s-reshape(sum(reshape(c,p,[],size(S,2)),2),p,[])];
c = [c, a-sum(reshape(c,size(c,1),q,[]),3)];
end

function z = conditional(h,c,d,p,q)
v = reshape(h(c+1)-h(d+1)-h(c-d+1),size(c,1),q,[]);
z = reshape(sum(reshape(sum(v,3),p,[],q),2),p,q);
end
