function [H,S,diagnostics]=KernelBR(X,Y,T,maxCenters,lambda)
%KERNELBR Optional nonlinear binary relevance with one shared ridge fit.
%   [H,S,d]=KernelBR(X,Y,T) returns decisions and unbounded L-by-Nt scores.
%   X is N-by-D, Y is binary L-by-N. Only training data enter the basis
%   and threshold calibration. maxCenters (768) limits kernel rank.
%   lambda (.18) is the regularizer of the shared multi-output ridge fit.
%   Use KernelBR_fit and KernelBR_predict to serve repeated queries.
if nargin<4, maxCenters=768; end
if nargin<5, lambda=.18; end
if nargout>2
    [model,diagnostics]=KernelBR_fit(X,Y,maxCenters,lambda);
else
    model=KernelBR_fit(X,Y,maxCenters,lambda);
end
if nargout>1
    [H,S]=KernelBR_predict(model,T);
else
    H=KernelBR_predict(model,T);
end
end
