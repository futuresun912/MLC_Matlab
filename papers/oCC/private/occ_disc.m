function Z = occ_disc(X)
%OCC_DISC Three training bins. Retain the original binary attributes as is.
% Thresholds follow the original 0.5 sample-SD and three-decimal rounding.
Z = double(X);
if nnz(Z)==nnz(Z==1), return; end
cols = find(sum(Z~=0,1)~=sum(Z==1,1));
for start=1:256:numel(cols)
    idx = cols(start:min(start+255,numel(cols)));
    A = full(Z(:,idx));
    mu = mean(A,1);
    radius = 0.5*std(A,0,1);
    low = round((mu-radius)*1000)/1000;
    high = round((mu+radius)*1000)/1000;
    Z(:,idx) = double(A>=high)-double(A<low);
end
end
