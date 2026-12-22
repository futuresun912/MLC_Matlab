function [G,S] = pacc_kernel(k,A,B)
% Mixtures of positive semidefinite kernels with a bias term.
D = A*B';
if k.sparseInput
    S = D;
    G = 0.8*D + 0.2*D.^2 + 1;
else
    R = max(0,sum(A.^2,2)+sum(B.^2,2)'-2*D);
    S = exp(-R);
    G = 0.5*S + 0.35*exp(-0.25*R) + 0.15*D + 1;
end
end
