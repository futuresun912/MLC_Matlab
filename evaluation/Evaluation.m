function [ExactM,HamS,MacroF1,MicroF1,counts]=Evaluation(Pre_Labels,test_target)
%EVALUATION Four higher-is-better scores for L-by-N binary label matrices.
% F1 is for class +1. A zero denominator contributes zero, including macro.
% The optional fifth output has per-label integer TP, FP and FN counts.
T=mlc_binary(test_target); H=mlc_binary(Pre_Labels,size(T));
diffs=xor(H,T);
ExactM=1-nnz(any(diffs,1))/size(T,2);
HamS=1-nnz(diffs)/numel(T);
hits=full(sum(H&T,2));
pred=full(sum(H,2)); pos=full(sum(T,2));
MacroF1=mean(2*hits./max(1,pred+pos));
MicroF1=2*sum(hits)/max(1,sum(pred)+sum(pos));
if nargout>4
    counts=struct('tp',hits,'fp',pred-hits,'fn',pos-hits);
end
end
