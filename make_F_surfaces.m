% Redraws the F surfaces (Figs 5, 7, 9, panels c-e) with softer lighting.
% Run in the folder that holds the <case>_3d_F_x*_y*_data.mat files (e.g. Data_revised/).
% Requires viridis.m on the MATLAB path (see README).
cases = {'Semi2D', '2D1', '2Dxy2'};
pts = [0.5 0.5; 0.25 0.75; 0.75 0.25];
for c = 1:numel(cases)
    fn = cases{c};
    for i = 1:3
        f = sprintf('%s_3d_F_x%g_y%g_data.mat', fn, pts(i,1), pts(i,2));
        if ~isfile(f), continue; end
        S = load(f);
        fig = figure('Units','inches','Position',[0 0 2.5 1.9]);
        s = surf(S.Z, S.W, S.F, 'EdgeColor','none','FaceColor','interp');
        cm = viridis(256); colormap(cm(70:end,:));
        shading interp; lighting gouraud; material dull;
        s.AmbientStrength = 0.65; s.DiffuseStrength = 0.55; s.SpecularStrength = 0.05;
        xlabel('\xi'); ylabel('\tau'); zlabel('F');
        view(30,10);
        if strcmp(fn,'2D1'), view(80,10); end
        camlight(-20,35);
        grid on; set(gca,'FontName','Times New Roman'); box on;
        exportgraphics(fig, sprintf('%s_3d_F_x%g_y%g.pdf', fn, pts(i,1), pts(i,2)), 'ContentType','image','Resolution',600);
        close(fig);
    end
end
