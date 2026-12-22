function [H,F] = ccridge_decode(B,S,order)
%CCRIDGE_DECODE One ridge chain from shared BR scores and label system.
%   With R'*R = S(order,order), regression on a prefix J has label
%   coefficients R(J,J) \ R(J,i). Propagate innovations instead of
%   solving all the nested systems. Training labels enter S only.
[n,L] = size(B);
if n == 0 || L == 0, H = zeros(L,n); F = H; return; end
R = chol(S(order,order));
Z = B(:,order);
E = zeros(n,L);
% Use matrix products across blocks and sequential feedback within each.
width = 32;
for lo = 1:width:L
    block = lo:min(lo+width-1,L);
    if lo > 1
        prev = 1:lo-1;
        Z(:,block) = Z(:,block) + E(:,prev)*R(prev,block);
    end
    for j = block
        if j > lo
            prev = lo:j-1;
            Z(:,j) = Z(:,j) + E(:,prev)*R(prev,j);
        end
        % Historical CC feeds rounded raw scores into the next step.
        % This matters for continuous latent coordinates in CPLST.
        E(:,j) = (round(Z(:,j)) - Z(:,j))/R(j,j);
    end
end
F = zeros(L,n);
F(order,:) = Z';
H = double(F >= 0.5);
end
