function [s,j]=pacc_topk(D,k)
% Stable row minima without sorting all training distances.
% Find each block's first minimum. Removing a winner invalidates only
% that one block in each row. Earlier columns always win exact ties.
[n,m]=size(D); row=(1:n)'; width=128; blocks=ceil(m/width);
if blocks*width>m, D(:,m+1:blocks*width)=Inf; end
[p,q]=min(reshape(D,n,width,blocks),[],2);
p=reshape(p,n,blocks); q=reshape(q,n,blocks);
s=zeros(n,k); j=s;
for c=1:k
    [s(:,c),h]=min(p,[],2);
    id=row+n*(h-1); offset=width*(h-1);
    j(:,c)=offset+q(id);
    if c<k
        D(row+n*(j(:,c)-1))=Inf;
        idx=row+n*(offset+(0:width-1));
        [a,b]=min(reshape(D(idx),n,width),[],2);
        p(id)=a; q(id)=b;
    end
end
end
