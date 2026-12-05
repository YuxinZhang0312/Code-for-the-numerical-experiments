clc
clear
% Two-dimensional example     exponential decay function  
% Discrete Operator Format Tkl = Σij  wij * (uk-i,l-j - 2ukl + uk+i,l+j)
% integral2  Precomputation
% When changing the parameters L and alpha, We need to precompute   "matrix_PSI_L_4,  matrix_B_L_4_alpha_1_5 " in advance
% example u_1(x) and L = 4 


% parameters
d = 2;
alpha = 1.5; % choose  alpha = 1.3， 1.5， 1.8
L = 4;       % choose L = 4

u = @(x1,x2) exp( - (x1.^2 + x2.^2) );    % e(-||x||^2)  exponential decay   L=4




%% For different cases, calculate the results under different step sizes
points = 0.1 * ones(1,d); real = compute_formula(alpha, d, points);
f = @(x1,x2) (u(points(1)-x1, points(2)-x2) - u(points(1),points(2))); 

C_2alpha = 2^alpha / pi^(d/2) * gamma((d+alpha)/2) / gamma(-alpha/2); 

% 远端 % 用于紧支集 和 指数衰减的计算
farTerm = - u(points(1),points(2)) * 4* pi/alpha * L^(-alpha);

% 1. 加载PSI矩阵（通用）
load(sprintf('precomputed_PSI_L_%d.mat', L), sprintf('matrix_PSI_L_%d', L));

% 2. 加载B矩阵（自动匹配alpha）
alpha_str = strrep(num2str(alpha), '.', '_');
load(sprintf('precomputed_matrix_B_L_%d_alpha_%s.mat', L, alpha_str), ...
     sprintf('matrix_B_L_%d_alpha_%s', L, alpha_str));
 
% 奇异部分涉及的积分值
integral1 = @(x) cos(x).^(alpha-2) - cos(x).^alpha; % 被积函数x^2y^2
integral2 = @(x) cos(x).^(alpha-2);                 % 被积函数x^2 或 y^2
integral3 = @(x) cos(x).^(alpha);                   % 被积函数x1
value1 = integral(integral1, 0,pi/4, 'RelTol', 1e-12, 'AbsTol', 1e-12);
value2 = integral(integral2, 0,pi/4, 'RelTol', 1e-12, 'AbsTol', 1e-12);
value3 = integral(integral3, 0,pi/4, 'RelTol', 1e-12, 'AbsTol', 1e-12);

start_N = 2;
% 计算不同步长下
for i = 1:9
    
    startTime = tic;
    h = L/(start_N^i);
    
    % 3. 调用Get_A（变量名直接拼接传参，h/value1/2/3需自己定义）
    W = Get_A(L, h, alpha, value1, value2, value3, ...
          eval(sprintf('matrix_PSI_L_%d', L)), ...
          eval(sprintf('matrix_B_L_%d_alpha_%s', L, alpha_str)));
 
    F = Get_F(L,h,f);
    RESULT = C_2alpha .* dot(W(:), F(:)) + C_2alpha/2 * farTerm;

    errorA(i) = abs(real -  RESULT); 
    time(i)=toc(startTime);
    fprintf('第%d次，步长：%f，误差%.4e，时间%.4f\n', i, h, errorA(i), toc(startTime));

end
format short e
error = errorA'
time = time'
format short g % 收敛阶：正常格式（小数/整数）输出
order = convergence(errorA)


% 计算收敛阶
function convergence_order = convergence(errorA)
    convergence_order = zeros(length(errorA)-1, 1); % 存储收敛阶
    for i = 2:length(errorA)
        p = log(errorA(i-1) / errorA(i)) / log(2);
        convergence_order(i-1) = p; % 存储收敛阶
    end
end

% 计算系数矩阵 W
function W = Get_A(L,h,alpha,value1,value2,value3,matrix_struct,matrix_B_L_2_alpha_0_5)

    h_str = strrep(num2str(h, 4), '.', '_'); % 步长小数点替换为下划线
    PSI_name = ['h_', h_str];
    B_name = ['B_h_', h_str];
    matrix_PSI = matrix_struct.(PSI_name);
    B_L_2_alpha_0_5 = matrix_B_L_2_alpha_0_5.(B_name);
    
    C = matrix_PSI .* B_L_2_alpha_0_5; % 6N*6N
    new_C = merge_cols(C); % 4N+1*4N+1
    
    W = Interpolation(L/h,L/h,h,new_C,alpha,value1,value2,value3); % 4N+1*4N+1矩阵 补充奇异部分的参数
end

% 计算 F 矩阵
function F = Get_F(L,h,f)

    N = L/h;     % 
    N = 2*N;
    xx =linspace(-L,L,2*N+1);     % 所有节点
    yy =linspace(-L,L,2*N+1);
    [X1, X2] = meshgrid(xx, yy);  % 生成二维网格矩阵
    F = f(X1, X2);                % 逐点计算函数值
    
end

% 生成克罗内克积矩阵并合并行列，4N+1*4N+1矩阵
function final_mat = merge_cols(kron_result)

    % 对克罗内克积矩阵的列合并和行合并操作（按 3、6、9… 的规律，将当前行 / 列与后一行 / 列相加）
    % 列合并：找到列索引为 3、6、9… 的列，将每列与其后一列（3+4、6+7、9+10…）相加，保留相加后的列，删除被合并的列；
    % 行合并：同理，找到行索引为 3、6、9… 的行，将每行与其后一行相加，保留相加后的行，删除被合并的行；
    % 合并顺序：建议先做列合并，再做行合并（顺序不影响最终结果，仅影响中间矩阵维度）。
    cols = size(kron_result, 2); % 总列数
    merge_cols = 3:3:cols;       % 3,6,9...（需确保merge_cols的最后一个值+1 ≤ cols）
    merge_cols = merge_cols(merge_cols + 1 <= cols); % 过滤掉最后一个可能越界的列

    % 2. 复制原矩阵，避免修改原始数据
    mat_after_col = kron_result;

    % 3. 向量化列合并（核心：批量相加，避免循环）
    mat_after_col(:, merge_cols) = mat_after_col(:, merge_cols) + mat_after_col(:, merge_cols + 1);

    % 4. 删除被合并的列（即merge_cols + 1列）
    mat_after_col(:, merge_cols + 1) = [];

    % ===================== 第三步：行合并操作 =====================
    % 1. 找到需要合并的行索引：3、6、9...（步长3）
    rows = size(mat_after_col, 1); % 列合并后的总行数
    merge_rows = 3:3:rows;         % 3,6,9...（过滤越界行）
    merge_rows = merge_rows(merge_rows + 1 <= rows);

    % 2. 向量化行合并
    mat_after_row = mat_after_col;
    mat_after_row(merge_rows, :) = mat_after_row(merge_rows, :) + mat_after_row(merge_rows + 1, :);

    % 3. 删除被合并的行（即merge_rows + 1行）
    mat_after_row(merge_rows + 1, :) = [];

    final_mat = mat_after_row; % 4N+1*4N+1矩阵
end

% 4N+1*4N+1矩阵 补充奇异部分的参数
function B = Interpolation(i,j,h,B,alpha,value1,value2,value3)
        
        s = 2*i-2  + 1;
        t = 2*j-2  + 1;
        
        result1 = 2*h^(-alpha)/(4-alpha) * value1;
        result2 = h^(-alpha)*(2/(2-alpha) - 4/(4-alpha)) * value2 +...
            4*h^(-alpha)/(4-alpha) * value3;
        result3 = 8*h^(4-alpha) * ( (1/(4-alpha) - 1/(2-alpha))* value2 + (1/(-alpha) - 1/(4-alpha))* value3);
        
        % 第一列
        B(s,t) =  B(s,t) + result1; 
        B(s+2,t) = B(s+2,t) + result2;
        B(s+4,t) = B(s+4,t)+ result1;
        
        % 第二列
        B(s,t+2) =B(s,t+2) + result2;
        B(s+2,t+2) =B(s+2,t+2) + result3;
        B(s+4,t+2) =B(s+4,t+2) + result2;
        
        
        B(s,t+4) =B(s,t+4) + result1; 
        B(s+2,t+4) =B(s+2,t+4) + result2;
        B(s+4,t+4) =B(s+4,t+4) + result1;
end


% 计算f=e^(-|x|^2)的真实值
function result = compute_formula(a, n, x)

    % 计算向量x的模长平方 |x|²
    norm_x_sq = sum(x.^2);  
    
    % 计算伽马函数比值 Γ((n+a)/2) / Γ(n/2)
    gamma_ratio = gamma((n + a) / 2) / gamma(n / 2);  
    
    % 计算合流超几何函数 ₁F₁(a1, b1, z)
    a1_1 = (a + n + 2) / 2;
    b1_1 = (n + 4) / 2;
    hypergeom1 = hypergeom([a1_1], [b1_1], -norm_x_sq);
    
    a1_2 = (a + n) / 2;
    b1_2 = (n + 2) / 2;
    hypergeom2 = hypergeom([a1_2], [b1_2], -norm_x_sq);
    
    % 计算括号内的部分：2|x|²*(α+n)/(n(n+2)) * (₁F₁(...) - ₁F₁(...))
    bracket_part = 2 * norm_x_sq * (a + n) / (n * (n + 2)) * hypergeom1 - hypergeom2;
    
    % 计算最终结果：2^α * Γ(...) * 括号内部分
    result = - 2^a * gamma_ratio * bracket_part;
end

