function [W,variable]=pacc_mi(Y)
%PACC_MI Symmetric binary mutual information in nats, Eq. (10).
% Reuse the contingency counts for all pairs. Exact independence is
% determined before the floating-point entropy subtraction on zero ties.
Y=double(Y); n=size(Y,1); t=full(sum(Y,1));
if nnz(Y)<.15*numel(Y), Y=sparse(Y); end
a=full(Y'*Y);
b=t'-a; c=t-a; d=n-a-b-c;
f=@(z) z.*log(max(z,1));
h=f(t)+f(n-t);
W=max(0,(f(a)+f(b)+f(c)+f(d)+n*log(n)-h'-h)/n);
W=(W+W')/2;
W(n*a==t'*t)=0;
W(1:size(W,1)+1:end)=0;
variable=t>0 & t<n;
end
