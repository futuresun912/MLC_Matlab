function index = pacc_order(n,seed)
%PACC_ORDER Deterministic Fisher-Yates order compatible with WEKA randomize.
% Reproduce the 48-bit generator in MATLAB, including nextInt rejection.
% Two base-2^24 limbs keep every multiply-add exact in double precision.
validateattributes(n,{'numeric'},{'integer','scalar','positive','<=',2^31-1});
validateattributes(seed,{'numeric'},{'scalar','integer','nonnegative','<',2^48});
m = 2^24;
a = 25214903917;
a0 = mod(a,m);
a1 = floor(a/m);
state = double(bitxor(uint64(seed),uint64(a)));
lo = mod(state,m);
hi = floor(state/m);
index = (1:n)';
for i = n:-1:2
    while true
        z = lo*a0+11;
        hi = mod(hi*a0+lo*a1+floor(z/m),m);
        lo = mod(z,m);
        bits = hi*128+floor(lo/2^17);
        if bitand(i,i-1)==0
            j = 1+floor(bits*i/2^31);
            break
        elseif bits < 2^31-mod(2^31,i)
            j = 1+mod(bits,i);
            break
        end
    end
    index([i,j]) = index([j,i]);
end
end
