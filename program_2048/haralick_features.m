function feats = haralick_features(glcm)
% glcm harus sudah dinormalisasi (jumlah = 1)

glcm = double(glcm);
[I, J] = meshgrid(1:size(glcm,1), 1:size(glcm,2));

% Marginal probabilities
px = sum(glcm,2);
py = sum(glcm,1);

ux = sum((1:length(px))'.*px);
uy = sum((1:length(py)).*py);

sx = sqrt(sum(((1:length(px))'-ux).^2 .* px));
sy = sqrt(sum(((1:length(py))-uy).^2 .* py));

% 1. Angular second moment (energy)
energy = sum(sum(glcm.^2));

% 2. Contrast
contrast = sum(sum((abs(I-J).^2).*glcm));

% 3. Correlation
correlation = sum(sum((I-ux).*(J-uy).*glcm)) / (sx*sy + eps);

% 4. Sum of squares: variance
variance = sum(sum(((I-ux).^2).*glcm));

% 5. Inverse difference moment (homogeneity)
homogeneity = sum(sum(glcm ./ (1 + (I-J).^2)));

% 6. Sum average
p_sum = zeros(1, 2*size(glcm,1));
for k = 2:2*size(glcm,1)
    p_sum(k) = sum(glcm(I+J == k));
end
sum_avg = sum((2:2*size(glcm,1)) .* p_sum);

% 7. Sum variance
sum_var = sum(((2:2*size(glcm,1)) - sum_avg).^2 .* p_sum);

% 8. Sum entropy
sum_entropy = -sum(p_sum .* log(p_sum + eps));

% 9. Entropy
entropy_val = -sum(sum(glcm .* log(glcm + eps)));

% 10. Difference variance
p_diff = zeros(1, size(glcm,1));
for k = 0:size(glcm,1)-1
    p_diff(k+1) = sum(glcm(abs(I-J) == k));
end
diff_var = var(p_diff);

% 11. Difference entropy
diff_entropy = -sum(p_diff .* log(p_diff + eps));

% 12. Information measure of correlation 1
HX = -sum(px .* log(px + eps));
HY = -sum(py .* log(py + eps));

HXY = entropy_val;
HXY1 = -sum(sum(glcm .* log((px * py) + eps)));

IMC1 = (HXY - HXY1) / max(HX, HY);

% 13. Information measure of correlation 2
HXY2 = -sum(sum((px * py) .* log((px * py) + eps)));
IMC2 = sqrt(1 - exp(-2*(HXY2 - HXY)));

% Output vector (13 fitur)
feats = [
    energy
    contrast
    correlation
    variance
    homogeneity
    sum_avg
    sum_var
    sum_entropy
    entropy_val
    diff_var
    diff_entropy
    IMC1
    IMC2
];
end
