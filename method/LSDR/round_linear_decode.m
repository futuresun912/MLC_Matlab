function [Y_pred,Y_real] = round_linear_decode(Z_pred,Vm,shift)
%ROUND_LINEAR_DECODE Decode to binary L-by-Nt labels, raw Nt-by-L scores.
%   Raw scores outside [0,1] can occur, e.g. in extrapolation. A threshold
%   at 0.5 keeps all predictions binary while retaining the original scores.
Y_real = Z_pred*Vm';
if nargin >= 3, Y_real = bsxfun(@plus,Y_real,shift); end
Y_pred = double(Y_real' >= 0.5);
end
