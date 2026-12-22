function [Z,Vm,shift] = cplst_encode(Y,M,X,lambda)
%CPLST_ENCODE Predictable label directions from N-by-L training labels.
%   ridge is applied only to the target block, retaining the original
%   no-intercept objective. Avoid constructing the N-by-N hat matrix.
Y = double(Y);
shift = full(mean(Y,1));
Yc = bsxfun(@minus,full(Y),shift);
if size(Y,2) <= size(Y,1)
    fitted = ridgereg_hat(X,lambda,Yc);
    Vm = mlc_label_basis(Yc'*fitted,M);
else
    % Compress the response dimension losslessly on very wide problems.
    [Q,R] = qr(Yc',0);
    fitted = ridgereg_hat(X,lambda,R');
    Vm = Q*mlc_label_basis(R*fitted,M);
end
if isempty(Vm), Vm = zeros(size(Y,2),1); end
Z = Yc*Vm;
end
