function [Z,R,ease] = occ_assoc_v2(X,Y,H)
% Y is N-by-L here. Do not center sparse N-by-D matrices explicitly.
n = size(X,1);
mx = full(mean(X,1));
my = full(mean(Y,1));
if nargin<3 || isempty(H)
    s2 = full(sum(X.^2,1));
else
    s2 = full(sum(X,1));  % binary-cache path only
end
dx = max(0,s2-n*mx.^2);
h = n*my.*(1-my);
sx = sqrt(dx);
sy = sqrt(max(0,h));
flat = dx<=64*eps(max(1,s2));
sx(flat) = 1;
sy(h<=0) = 1;
if nargin<3 || isempty(H)
    Z = (full(X'*Y)-n*(mx'*my))./(sx'*sy);
    R = (full(Y'*Y)-n*(my'*my))./(sy'*sy);
else
    d = size(X,2);
    Z = full(H(1:d,d+1:end))./(sx'*sy);
    R = full(H(d+1:end,d+1:end))./(sy'*sy);
end
Z(flat,:) = 0;
Z(:,h<=0) = 0;
R(h<=0,:) = 0;
R(:,h<=0) = 0;
Z = min(1,max(-1,Z));
R = min(1,max(-1,(R+R')/2));
ease = max(abs(Z),[],1).*sqrt(h./(h+5));
end
