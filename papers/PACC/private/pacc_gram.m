function K=pacc_gram(aux,Z)
% Mixed kernels motivated by the full-input PACC-LDF implementation.
A=aux.centers;
if ~issparse(A) && issparse(Z)
    D=full(Z)*A';
else
    D=full(Z*A');
end
if aux.binary
    K=1+.8*D+.2*D.^2;
else
    t=exp(-.25*max(0,sum(Z.^2,2)+sum(A.^2,2)'-2*D));
    K=1+.5*(t.^2).^2+.35*t+.15*D;
end
end
