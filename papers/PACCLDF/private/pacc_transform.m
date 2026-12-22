function Z = pacc_transform(k,X)
if k.sparseInput
    Z = X ./ max(1e-12,sqrt(sum(X.^2,2)));
else
    Z = max(-5,min(5,(X-k.center)./k.scale)) / sqrt(size(X,2));
end
end
