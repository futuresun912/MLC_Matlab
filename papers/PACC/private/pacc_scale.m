function [Z,t]=pacc_scale(X,t,categorical)
% The caller fits this map using only rows available to the current fit.
fit=nargin>2;
if fit
    t=struct();
    t.width=size(X,2); t.category=sort(unique(categorical(:)'));
    t.level=cell(1,numel(t.category));
    t.keep=setdiff(1:t.width,t.category);
end
X=double(X);
Z=X(:,t.keep);
for j=1:numel(t.category)
    a=full(X(:,t.category(j)));
    if fit, t.level{j}=unique(a)'; end
    Z=[Z double(a==t.level{j})]; %#ok<AGROW>
end
if fit
    high=full(max(Z,[],1)); low=full(min(Z,[],1));
    t.active=find(high>low);
end
Z=Z(:,t.active);
if fit
    t.binary=nnz(Z)==nnz(Z==1);
    t.mean=zeros(1,size(Z,2)); t.scale=ones(size(t.mean));
    if ~t.binary
        c=find(full(sum(Z~=0 & Z~=1,1))>0);
        t.mean(c)=full(mean(Z(:,c),1));
        t.scale(c)=max(realmin,full(std(Z(:,c),0,1)));
    end
end
if ~t.binary, Z=(full(Z)-t.mean)./t.scale; end
end
