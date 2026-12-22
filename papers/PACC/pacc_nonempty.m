function [Y,logmap]=pacc_nonempty(parents,tables)
%PACC_NONEMPTY Maximize joint probability subject to at least one label.
% Inputs use pacc_infer's logit tables and parent ordering. The returned
% log probability uses the original normalized joint distribution.
% This optional decision constraint is appropriate only for tasks where
% an empty label set is known to be inadmissible. It can change the MAP.
[Y,logmap]=pacc_bp(parents,tables,true);
end
