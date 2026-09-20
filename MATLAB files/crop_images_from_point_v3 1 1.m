function select_anchor_script
    % Using a function container allows persistent variables to stay in memory
    
    % --- Persistent Variables (The Script's Memory) ---
    persistent last_save_path last_path20 last_path40

    % --- 1. Select Save Destination (Only if not already set) ---
    if isempty(last_save_path) || ~exist(last_save_path, 'dir')
        last_save_path = uigetdir('', 'Select Folder to Save the Cropped Images');
        if isequal(last_save_path, 0)
            last_save_path = []; % Reset if canceled
            disp('Canceled save folder selection.');
            return;
        end
    end

    % --- 2. Select the Images (Starting from the last used folders) ---
    % Setup initial search paths
    if isempty(last_path20) || ~exist(last_path20, 'dir'), start_path20 = ''; else, start_path20 = last_path20; end
    if isempty(last_path40) || ~exist(last_path40, 'dir'), start_path40 = ''; else, start_path40 = last_path40; end

    % Prompt user to select the 20x image
    [file20, path20] = uigetfile({'*.jpg;*.png;*.tif;*.bmp', 'Image Files'}, 'Select the Zoomed-out Image', start_path20);
    if isequal(file20, 0)
        disp('Canceled 20x image selection.');
        return;
    end
    last_path20 = path20; % Remember this folder
    img20 = imread(fullfile(path20, file20));

    % Prompt user to select the 40x image
    [file40, path40] = uigetfile({'*.jpg;*.png;*.tif;*.bmp', 'Image Files'}, 'Select the Zoomed-In Image', start_path40);
    if isequal(file40, 0)
        disp('Canceled 40x image selection.');
        return;
    end
    last_path40 = path40; % Remember this folder
    img40 = imread(fullfile(path40, file40));

    % Close previous figures to keep screen clean
    close all;

    % --- 3. Setup the UI for Side-by-Side Viewing ---
    figure('Name', 'Select 1 Corresponding Anchor Point', 'Position', [100, 100, 1200, 600]);

    % Display 40x image on the left
    ax40 = subplot(1, 2, 1);
    imshow(img40);
    title(ax40, 'Zoomed-in Image -> Click an Anchor Point Here');

    % Display 20x image on the right
    ax20 = subplot(1, 2, 2);
    imshow(img20);
    title(ax20, 'Zoomed-out Image - Waiting...');

    % --- 4. Single Point Selection ---
    % 1. Get point on 40x image
    axes(ax40);
    [x40, y40] = ginput(1);
    hold(ax40, 'on'); 
    plot(ax40, x40, y40, 'ro', 'MarkerSize', 10, 'LineWidth', 2); 
    hold(ax40, 'off');

    % Update titles
    title(ax40, 'Zoomed-in Image - Point Selected');
    title(ax20, 'Zoomed-out Image -> Click the SAME Anchor Point Here');

    % 2. Get corresponding point on 20x image
    axes(ax20);
    [x20, y20] = ginput(1);
    hold(ax20, 'on'); 
    plot(ax20, x20, y20, 'go', 'MarkerSize', 10, 'LineWidth', 2); 
    hold(ax20, 'off');
    title(ax20, '20x Image - Point Selected');

    % --- 5. Calculate Dimensions & Boundary Check ---
    scale = 20 / 40; % 0.5
    [h40, w40, ~] = size(img40);

    crop_w = round(w40 * scale);
    crop_h = round(h40 * scale);

    x_min = round(x20 - (x40 * scale));
    y_min = round(y20 - (y40 * scale));
    x_max = x_min + crop_w - 1;
    y_max = y_min + crop_h - 1;

    [h20, w20, ~] = size(img20);
    is_clipped = (x_min < 1) || (y_min < 1) || (x_max > w20) || (y_max > h20);

    if is_clipped
        warndlg('The selected 40x field of view extends outside the bounds of the 20x image. Operation canceled.', 'Clipping Detected');
        fprintf('\n[ERROR] Image not saved: Target area requires out-of-bounds clipping.\n');
        return; 
    end

    % --- 6. Crop, Save, and Display ---
    final_cropped20 = img20(y_min:y_max, x_min:x_max, :);

    [~, name20, ext20] = fileparts(file20);
    [~, name40, ext40] = fileparts(file40);
    save_filename = fullfile(last_save_path, [name20,'to', name40, '_cropped', ext20]);
    save_filename2 = fullfile(last_save_path, [name40, '_original', ext40]);


    imwrite(final_cropped20, save_filename);
    imwrite(img40, save_filename2);

    fprintf('Success! Cropped image saved to:\n%s\n', save_filename);

    figure('Name', 'Clipped Zoomed-out Region', 'Position', [400, 300, 600, 600]);
    imshow(final_cropped20);
    title('Final Clipped Zoomed Out Image (Saved to Folder)');
end