function [acc,prec,rec,f1]=mlc_average(T,H,dim)
%MLC_AVERAGE Jaccard, precision, recall and F1 from shared positive counts.
T=mlc_binary(T); H=mlc_binary(H,size(T));
tp=full(sum(T&H,dim)); truth=full(sum(T,dim)); pred=full(sum(H,dim));
acc=mean(tp./max(1,truth+pred-tp));
prec=mean(tp./max(1,pred));
rec=mean(tp./max(1,truth));
f1=mean(2*tp./max(1,truth+pred));
end
