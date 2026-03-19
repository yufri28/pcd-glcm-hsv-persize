clc; clear; close all; warning off all;

% Perhitungan Manual Berdasarkan BAB 3
%----------- GLCM-------------------%
% Preprocessing: Konversi RGB ke grayscale (rgb2gray)
rgb(:,:,1) = [125,150,96; 70,50,60; 114,17,8];    
rgb(:,:,2) = [90,117,90; 115,105,55; 112,59,27];  
rgb(:,:,3) = [100,93,55; 110,95,80; 88,21,78];
I = rgb2gray(uint8(rgb));
% 1. Kuantisasi (GrayLimits)
% 2. Co-Occurrence Matrix
coOccurrence = graycomatrix(I,'Offset',[0 1],'Symmetric',true,'NumLevels',8);
% 4. Normaalisasi Matriks
GLCM = coOccurrence./sum(coOccurrence(:));
haralick = haralickTextureFeatures(GLCM);


 

N = size(GLCM,1);
[row, col] = size(GLCM);
idx_row = repmat((0:N-1)', 1, N);
idx_col = repmat(0:N-1, N, 1);

px = sum(GLCM,2);
py = sum(GLCM,1);
mu_x = sum(sum(GLCM .* idx_row)); % rata-rata x 
mu_y = sum(sum(GLCM .* idx_col)); % rata-rata y

sigma_x = sqrt(sum(sum(GLCM .* (idx_row - mu_x).^2))); % std deviasi x
sigma_y = sqrt(sum(sum(GLCM .* (idx_col - mu_y).^2))); % std deviasi y
Px_plus_y = zeros(2*N, 1);
Px_min_y = zeros(N,1);
for i = 0:N-1
    for j = 0:N-1
        Px_plus_y(i + j + 1) = Px_plus_y(i + j + 1) + GLCM(i + 1, j + 1);
    end
end
for k = 0:N-1
    for i = 1:N
        j = i - k;
        if j > 0 && j <= N
            Px_min_y(k + 1) = Px_min_y(k + 1) + GLCM(i, j);
        end
    end
end
mu_x_plus_y = sum((0:2*N-1) .* Px_plus_y');
mu_x_min_y = sum((0:N-1) .* Px_min_y');

HX = sum(px(px~=0) .* -log(px(px~=0)));
HY = sum(py(py~=0) .* -log(py(py~=0)));
HXY = sum( GLCM(GLCM~=0) .*-log(GLCM(GLCM~=0)));
HXY1 = 0;
HXY2 = 0;
for i = 1:N
    for j = 1:N
        if GLCM(i, j) ~= 0
            HXY1 = HXY1 + GLCM(i, j) * -log(px(i) * py(j));
        end
%         numerator = 0;
%         denominator = 0;
%           for k = 1:N_col
%             numerator = numerator + GLCM(i, k) * GLCM(j, k); 
%             denominator = denominator + px(i) * py(k);
%           end
% 
%         numerator_list(i, j) = numerator; % Simpan nilai numerator
%         denominator_list(i, j) = denominator; % Simpan nilai denominator
%         if denominator ~= 0
%             Q(i,j) = numerator / denominator;
%         end 
    end
end


for i = 1:numel(px)
    for j = 1:numel(py)
        if px(i) ~= 0 && py(j) ~= 0
            HXY2 = HXY2 + (px(i) * py(j)) * -log(px(i) * py(j));
        end
    end
end
% [eigen_vectors, eigen_values] = eig(Q);
% sorted_eigen_values = sort(diag(eigen_values), 'descend');

CONT = sum(sum((idx_row-idx_col).^2 .* GLCM));
CORR = sum(sum((idx_row - mu_x) .*(idx_col - mu_y) .*  GLCM)) / (sigma_x * sigma_y);
ASM = sum(sum(GLCM .^2));
IDM = sum(sum(GLCM ./(1+(idx_row-idx_col).^2)));
ENT = sum( GLCM(GLCM~=0) .*-log(GLCM(GLCM~=0)));
VAR = sum(sum(GLCM.*(idx_row-mu_x).^2));
SAVE = sum((0:2*N-1) .* Px_plus_y'); % == mu_x+y
SVAR = sum(((0:2*N-1)-SAVE).^2 .* Px_plus_y'); 
SENT = sum(Px_plus_y(Px_plus_y~=0) .* -log(Px_plus_y(Px_plus_y~=0)));
DVAR = sum(((0:N-1)-mu_x_min_y).^2 .* Px_min_y');
DENT = sum(Px_min_y(Px_min_y~=0) .* -log(Px_min_y(Px_min_y~=0)));
IMC1 = (HXY-HXY1)/max(HX,HY);
IMC2 = sqrt(1-exp(-2*(HXY2-HXY)));
% MCC = sqrt(sorted_eigen_values(2));

% stats = graycoprops(coOccurrence,{'Contrast','Correlation','Energy','Homogeneity'});
% contrast = stats.Contrast;
% correlation = stats.Correlation;
% energy = stats.Energy;
% homogeneity = stats.Homogeneity;
fiturtekstur = [CONT,CORR,ASM,IDM,VAR,ENT,SAVE,SVAR,SENT,DVAR,DENT,IMC1,IMC2];

%----------- HSV-------------------%
% Preprocessing: Konversi RGB ke HSV (rgb2hsv)
HSV = rgb2hsv(uint8(rgb));
fiturwarna = zeros(3,1);
% 1. Mencari properti mean komponen H,S,V
for i=1:3
    fiturwarna(i,:) = mean(HSV(:,:,i),"all");
    fiturwarna(i+3,:) = std(HSV(:,:,i),0,'all');
end

% KNN
fileknn = readtable('knn.xlsx');
data = table2cell(fileknn(:,:));
fiturlatih = cell2mat(data(1:10,1:19));
kelas = string(data(1:10,20));
fituruji = cell2mat(data(11,1:19));

mdl = fitcknn(fiturlatih,kelas,'NumNeighbors',3);
kelaskeluaran = predict(mdl,fituruji);



