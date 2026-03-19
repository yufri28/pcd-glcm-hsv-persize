clc; clear;close all; warning off all;

kelas = ["Baik","Cukup Baik","Kurang Baik"]';
data = [];

for i = 1:numel(kelas)
    folder = kelas(i);
    folderpath = fullfile('trainingResized',folder);
    file = dir(fullfile(folderpath, '*.jpg'));
    for j = 1:numel(file)
        filename = file(j).name;
        imgpath = fullfile(folderpath,filename);
        img = imread(imgpath);
        grayimg = rgb2gray(img); %Konversi img RGB ke grayscale
        glcm = graycomatrix(grayimg,'Offset',[0 1],'GrayLimits',[0 255]);
        glcmTr = glcm';
        MatrSim = glcm + glcmTr;
        glcmNorm = MatrSim./sum(MatrSim(:));

        ukuranGLCM = size(glcmNorm);
        [row,col] = meshgrid(1:ukuranGLCM(1),1:ukuranGLCM(2));

        datalatih(j,:) = [filename,imgpath,folder];

        haralick(j,1:14) = haralickTextureFeatures(glcm);

        stats = graycoprops(glcm,{'all'});
%         5 fitur utama
        contrast = stats.Contrast; %1
        correlation = stats.Correlation; %2
        energy = stats.Energy; %3
        homogeneity = stats.Homogeneity; %4
        entropy = - sum( glcmNorm(glcmNorm~=0) .*...
                log(glcmNorm(glcmNorm~=0))); %5
%         7 fitur turunan
        sum_square = haralick(j,4); %6
        sum_avr = haralick(j,6); %7
        sum_var = haralick(j,7); %8
        sum_ent = haralick(j,8); %9
        dif_var = haralick(j,10); %10
        dif_ent = haralick(j,11); %11
        imc1 = haralick(j,12); %12
        imc2 = haralick(j,13); %13
        maxcorCoef = haralick(j,14); %14

        fiturtekstur(j,:) = [contrast,correlation,energy,homogeneity,entropy,sum_square,sum_avr,sum_var,sum_ent,dif_var,dif_ent,imc1,imc2,maxcorCoef];

        
        hsvimg = rgb2hsv(img);
        for k = 1:3
            fiturwarna(j,k) = mean(hsvimg(:,:,k),'all'); %15-17
            fiturwarna(j,k+3) = std(hsvimg(:,:,k),0,'all'); %18-20
        end
    end
    data = [data;datalatih fiturtekstur fiturwarna];
end
save('data.mat','data');
