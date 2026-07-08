function latexTable = generateLatexTable(T)
    % Get table size
    [nRows, nCols] = size(T);

    % Begin LaTeX table
    latexTable = '\begin{table}[h]\centering\caption{Accuracy Table}\label{tab:accuracy}\begin{tabular}{l';
    for col = 1:nCols
        latexTable = [latexTable, 'c'];
    end
    latexTable = [latexTable, '}\hline'];

    % Add table header
    latexTable = [latexTable, ' & ', strjoin(T.Properties.VariableNames, ' & '), ' \\ \hline'];

    % Add table rows
    for row = 1:nRows
        rowName = T.Properties.RowNames{row};
        rowValues = T{row, :};
        rowStr = sprintf('%.2f', rowValues(1));
        for col = 2:nCols
            rowStr = [rowStr, sprintf(' & %.2f', rowValues(col))];
        end
        latexTable = [latexTable, sprintf('%s & %s \\ \hline', rowName, rowStr)];
    end

    % End LaTeX table
    latexTable = [latexTable, '\end{tabular}\end{table}'];
end