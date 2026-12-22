function [Z,Vm,shift] = plst_encode(Y,M)
%PLST_ENCODE Principal components of N-by-L training responses.
Y = double(Y);
shift = full(mean(Y,1));
Yc = bsxfun(@minus,full(Y),shift);
if size(Y,1) >= size(Y,2)
    Vm = mlc_label_basis(Yc'*Yc,M);
else
    [U,s] = mlc_label_basis(Yc*Yc',M);
    Vm = bsxfun(@rdivide,Yc'*U,sqrt(s)');
end
if isempty(Vm), Vm = zeros(size(Y,2),1); end
Z = Yc*Vm;
end
