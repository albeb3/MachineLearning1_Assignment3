k_values = [1,2,3,4,5,10,15,20,30,40,50];
specificity = T_specificty{:, 1};
sensitivity = T_sensitivity{:, 1};
precision = T_precision{:, 1};
f_measure = T_F_measure{:, 1};
accuracy = T_accuracy{:, 1} ;

figure;
%plot(k_values, accuracy, '-o', 'DisplayName', 'Accuracy');

plot(k_values, sensitivity, '-x', 'DisplayName', 'Sensitivity');
hold on;
plot(k_values, specificity, '-s', 'DisplayName', 'Specificity');
plot(k_values, precision, '-d', 'DisplayName', 'Precision');
plot(k_values, f_measure, '-*', 'DisplayName', 'F Measure');

% Evidenzia alcune ascisse con xline
% 
% 
xline(3, '-b', 'LineWidth', 0.5, 'DisplayName', 'x = 3');
xline(4, '-g', 'LineWidth', 0.5, 'DisplayName', 'x = 4');
xline(5, '-r', 'LineWidth', 0.5, 'DisplayName', 'x = 5');


hold off;

% Aggiungi la legenda
legend('show', 'Location', 'best');

% Personalizzazione del grafico
title('Performance Metrics vs. k Values');
xlabel('k Values');
ylabel('Metrics');
grid on;

% Generate LaTeX code
latexTable = generateLatexTable(T_F_measure);

% Display LaTeX code (optional)
disp(latexTable);

% Write LaTeX code to file
fid = fopen('table_accuracy.tex', 'w');
fprintf(fid, '%s\n', latexTable);
fclose(fid);