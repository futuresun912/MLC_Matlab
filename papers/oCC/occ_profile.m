function opts=occ_profile(X,mode)
%OCC_PROFILE Opt-in settings for oCC_train and the two wrapper functions.
%   X contains only the training features. 'continuous' keeps the V10
%   binary fit and enables V11 for designs with nonbinary values.
%   'balanced' uses the continuous policy with equal FP and FN costs.
%   'full' enables V11 on all inputs. 'cosine' adds the experimental
%   sparse margin alternative. Use the same mode throughout an evaluation.
%   'v13' adds support-aware node fits and rare-label calibration.
%   'v12' adds validation-only threshold changes and paired binary subspaces.
if nargin<2, mode='continuous'; end
mode=validatestring(mode,{'continuous','full','cosine','balanced','v12','v13'});
validateattributes(X,{'numeric','logical'},{'2d','nonempty','real'});
opts=struct('enhance',true,'v4',true,'v5',true,'v6',true,'v7',true, ...
    'v8',true,'v9',true,'v10',true,'seed',1,'shared',false,'softParents',true);
opts.v11=any(strcmp(mode,{'full','cosine','v12','v13'})) || nnz(X)~=nnz(X==1);
if strcmp(mode,'v13'), opts.v13=true; end
if any(strcmp(mode,{'v12','v13'})), opts.v12=true; end
if strcmp(mode,'cosine'), opts.maskCosine=true; end
if strcmp(mode,'balanced'), opts.equalCost=opts.v11; end
end
