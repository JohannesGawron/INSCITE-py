import polars as pl
from pathlib import Path
import re
import numpy as np
from inscite_py.model.get_A_matrix import get_allele_matrices
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import jax.numpy as jnp
import jax
from jax.scipy.stats import binom
from scipy.optimize import minimize


jax.config.update('jax_enable_x64', True)
np.seterr(all='warn')

# Set random seeds for reproducibility
# np.random.seed(42)
# JAX uses explicit random keys, but set numpy seed for scipy


def load_data(cappseq_dir: str) -> tuple[dict[str, pl.DataFrame], jnp.array]:
    """
    Load cappseq variant calls from the specified directory.
    
    Parameters:
    cappseq_dir (str): Path to the directory containing cappseq variant call files.
    
    Returns:
    tuple[dict[str, pl.DataFrame], jnp.array]: Dictionary of cappseq DataFrames and array of pseudotime points.
    """
    cappseq_tables = {}
    for file in Path(cappseq_dir).glob('LYM004*'):
        if file.is_file():
            table_name = file.stem
            cappseq_tables[table_name] = pl.read_csv(str(file), separator='\t')
            # Transform the first column format from chr1:203275512,T to chr1.203275512.C_T
            df = cappseq_tables[table_name]
            first_col = 'id_base'
            cappseq_tables[table_name] = df.with_columns(
                pl.concat_str([
                pl.col(first_col).str.extract(r'(chr\d+):', 1),
                pl.lit(':'),
                pl.col(first_col).str.extract(r':(\d+),', 1),
                pl.lit(':'),
                pl.col('ref'),
                pl.lit('/'),
                pl.col('alt')
                ]).alias(first_col),
            (pl.col('AF').str.replace('%', '').cast(pl.Float64) / 100.0).alias('AF'),
            ).select('id_base','depth', 'Supporting_reads', 'AF')

            cappseq_tables = dict(sorted(cappseq_tables.items(), key=lambda x: extract_patient_number(x[0])))

    # Extract Time points in pseudotime from cappseq table names into a numerical vector
    pseudotime_points = jnp.array([extract_patient_number(table_name)-1 for table_name in cappseq_tables.keys()])

    return cappseq_tables, pseudotime_points


# Sort cappseq_tables by the patient number (P?) in the table name

def extract_patient_number(name):
    match = re.search(r'LYM004-P(\d+)', name)
    return int(match.group(1)) if match else float('inf')


def get_cappseq_variants(cappseq_tables: dict[str, pl.DataFrame]) -> list[str]:
    """
    Get the union of all variant IDs from all cappseq tables.
    
    Parameters:
    cappseq_tables (dict[str, pl.DataFrame]): Dictionary of cappseq DataFrames.
    
    Returns:
    list[str]: List of unique variant IDs across all tables.
    """
    
    all_variant_ids = set()
    for _, table in cappseq_tables.items():
        all_variant_ids.update(table['id_base'].to_list())
    
    return list(all_variant_ids)


scDNA_df = pl.read_csv('/cluster/work/bewi/members/jgawron/INTeRCePT/pipeline_output/mondrian/test/patients/PID2236/G2022_498/GFB-14191/COMPASS/PID2236.G2022_498.GFB-14191.genes.COMPASS_nodes_genotypes.tsv', separator='\t')


def filter_scDNA_df_to_cappseq_variants(alt_allele_matrix: pl.DataFrame, allele_count_matrix: pl.DataFrame, all_cappseq_variants: list[str]) -> pl.DataFrame:
    """
    Filter scDNA DataFrame to keep only columns corresponding to cappseq variants.
    Parameters:
    alt_allele_matrix (pl.DataFrame): DataFrame containing scDNA alternative allele counts.
    allele_count_matrix (pl.DataFrame): DataFrame containing scDNA total allele counts.
    all_cappseq_variants (list[str]): List of variant IDs from cappseq data.

    Returns:
    tuple[pl.DataFrame, pl.DataFrame]: Filtered alt_allele_matrix and allele_count_matrix.
    """
    alt_allele_matrix_filtered = alt_allele_matrix.filter(pl.col('variant').is_in(all_cappseq_variants))
    allele_count_matrix_filtered = allele_count_matrix.filter(pl.col('variant').is_in(all_cappseq_variants))

    return alt_allele_matrix_filtered, allele_count_matrix_filtered


def filter_cappseq_tables_to_scDNA_variants(cappseq_tables: dict[str, pl.DataFrame], scDNA_variant_cols: list[str]) -> dict[str, pl.DataFrame]:
    """
    Filter each cappseq table to keep only rows where id_base matches a variant called in scDNA seq.
    
    Parameters:
    cappseq_tables (dict[str, pl.DataFrame]): Dictionary of cappseq DataFrames.
    scDNA_variant_cols (list[str]): List of variant IDs from scDNA data.
    
    Returns:
    dict[str, pl.DataFrame]: Filtered cappseq tables.
    """

    for table_name in cappseq_tables:
        cappseq_tables[table_name] = cappseq_tables[table_name].filter(
            pl.col('id_base').is_in(scDNA_variant_cols)
        ).select(['id_base', 'depth', 'Supporting_reads', 'AF'])

    return cappseq_tables


def convert_cappseq_data(cappseq_tables: dict[str, pl.DataFrame]) -> tuple[jnp.array, jnp.array, jnp.array]:
    """
    Convert cappseq data into three numpy arrays containing the different variants (firsts index) and time pints(second index) for depth, supporting reads, and VAFs respectively.
    
    Parameters:
    cappseq_tables (dict[str, pl.DataFrame]): Dictionary of cappseq DataFrames.
    
    Returns:
    tuple[jnp.array, jnp.array, jnp.array]: Depth matrix, supporting reads matrix, and VAF matrix.
    """


    depth_tables = []
    supporting_reads_tables = []
    vaf_tables = []

    for table_name, table in cappseq_tables.items():
        depth_table = table.select(['id_base', 'depth']).rename({'depth': f'depth_{table_name}'})
        supporting_reads_table = table.select(['id_base', 'Supporting_reads']).rename({'Supporting_reads': f'Supporting_reads_{table_name}'})
        vaf_table = table.select(['id_base', 'AF']).rename({'AF': f'AF_{table_name}'})

        depth_tables.append(depth_table)
        supporting_reads_tables.append(supporting_reads_table)
        vaf_tables.append(vaf_table)

    capp_seq_depths = depth_tables[0]
    cappseq_supporting_reads = supporting_reads_tables[0]
    cappseq_vafs = vaf_tables[0]
    
    for idx, dt in enumerate(depth_tables[1:]):
        capp_seq_depths = capp_seq_depths.join(dt, on='id_base', how='full', suffix = list(cappseq_tables.keys())[idx+1], coalesce=True)
    for idx, srt in enumerate(supporting_reads_tables[1:]):
        cappseq_supporting_reads = cappseq_supporting_reads.join(srt, on='id_base', how='full', suffix = list(cappseq_tables.keys())[idx+1], coalesce=True)
    for idx, vt in enumerate(vaf_tables[1:]):
        cappseq_vafs = cappseq_vafs.join(vt, on='id_base', how='full', suffix = list(cappseq_tables.keys())[idx+1], coalesce=True)

    return capp_seq_depths.drop('id_base').to_jax(), cappseq_supporting_reads.drop('id_base').to_jax(), cappseq_vafs.drop('id_base').to_jax()


def plot_cappseq_vafs(cappseq_vafs: pl.DataFrame, pseudotime_points: jnp.ndarray, output_path: str) -> None:
    """
    Plot cappseq VAFs over pseudotime points as a heatmap.
    
    Parameters:
    cappseq_vafs (pl.DataFrame): DataFrame containing cappseq VAFs.
    pseudotime_points (jnp.ndarray[int]): List of pseudotime points corresponding to cappseq tables.
    output_path (str): Path to save the plot.
    """
    variant_ids = cappseq_vafs['id_base'].to_list()
    pseudotime_points = pseudotime_points.tolist()

    
    # Create matrix for heatmap (variants x timepoints)
    vaf_matrix = cappseq_vafs.drop('id_base').to_numpy()
    # Sort rows by the first time point where a non-NaN value appears
    first_non_nan_idx = np.array([
        np.where(~np.isnan(row))[0][0] if np.any(~np.isnan(row)) else len(row)
        for row in vaf_matrix
    ])
    # Within each group of rows with same first non-nan index, sort by last non-nan index
    last_non_nan_idx = np.array([
        np.where(~np.isnan(row))[0][-1] if np.any(~np.isnan(row)) else -1
        for row in vaf_matrix
    ])
    # Create combined sorting key: primary by first_non_nan_idx, secondary by last_non_nan_idx
    sorted_indices = np.lexsort((last_non_nan_idx, first_non_nan_idx))
    vaf_matrix = vaf_matrix[sorted_indices]
    variant_ids = [variant_ids[i] for i in sorted_indices]
    # Create a masked array for NaN values
    vaf_matrix_masked = np.ma.masked_invalid(vaf_matrix)
    
    plt.figure(figsize=(12, max(6, len(variant_ids) * 0.3)))
    
    # Set colormap with grey for masked (NaN) values
    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color='lightgray')
    plt.imshow(vaf_matrix_masked, aspect='auto', cmap=cmap, vmin=0, vmax=np.nanmax(vaf_matrix))
    
    
    plt.xlabel('Pseudotime Points', fontsize=30)
    plt.ylabel('Variants', fontsize=30)
    cbar = plt.colorbar(label='VAF', shrink=0.3, aspect=10, anchor=(1.0, 1.0), pad=0.02)
    cbar.ax.yaxis.label.set_size(30)
    cbar.ax.tick_params(labelsize=30)
    
    plt.xticks(range(len(pseudotime_points)), [f'P{p}' for p in pseudotime_points], fontsize = 20)
    plt.yticks(range(len(variant_ids)), variant_ids, fontsize=15)
    
    plt.tight_layout()


    plt.savefig(output_path, dpi=150)


def compute_expected_cappseq_VAF(alt_allele_matrix: pl.DataFrame, allele_count_matrix: pl.DataFrame, clone_fractions: jnp.array) -> pl.DataFrame:
    """
    Compute expected cappseq VAFs from scDNA data.
    
    Parameters:
    alt_allele_matrix (pl.DataFrame): DataFrame containing alt allele counts.
    allele_count_matrix (pl.DataFrame): DataFrame containing total allele counts.
    clone_fractions: A point on the simplex representing the relative abundance of each clone.
    
    Returns:
    pl.DataFrame: DataFrame containing expected cappseq VAFs.
    """
    X = alt_allele_matrix.drop('variant').to_jax()
    X = jnp.nan_to_num(X, nan=0.0)
    X_prime = allele_count_matrix.drop('variant').to_jax()
    X_prime = jnp.nan_to_num(X_prime, nan=0.0)

    expected_alt_alleles = X @ jnp.array(clone_fractions)
    expected_counts = X_prime @ jnp.array(clone_fractions)

    # Safe division to avoid NaN gradients when expected_counts is 0
    # We replace 0 with 1.0 in the denominator, but the result is masked anyway.
    # Crucially, this prevents 0/0 or x/0 which can cause NaNs in gradients.
    expected_counts_safe = jnp.where(expected_counts == 0, 1.0, expected_counts)
    
    expected_vafs = jnp.where(
        expected_counts != 0,
        expected_alt_alleles / expected_counts_safe,
        jnp.nan
    )

    return(expected_vafs)


def log_binom(supporting_reads, depth, vaf):
    
    # Compute log-likelihood, return 0 if invalid
    valid = ~jnp.isnan(supporting_reads) & ~jnp.isnan(depth) & ~jnp.isnan(vaf) & (depth > 0)
    log_likelihood = jnp.where(
        valid,
        binom.logpmf(supporting_reads.astype(int), depth.astype(int), vaf),
        0.0
    )
    return log_likelihood

log_binomial_model = jax.vmap(jax.vmap(log_binom))


def predict_clonal_fractions(growth_rate_vector: jnp.array, pseudotime: float, initial_condition: jnp.array) -> jnp.array:
    """
    Parametrize clone fractions using fitness-based model. growth_rate=ln(fitness). We parametrize by growth rate.
    Args:
        growth_rate_vector: relative growth rates for clones 2 to n (clone 1 has growth_rate 0)
        pseudotime: time point
        initial_condition: initial frequencies of clones (sum to 1)
    
    Returns:
        Clone fractions at given pseudotime
    """
    growth_rate_vector = jnp.concatenate([jnp.array([0]), growth_rate_vector])
    # Exponential growth model with normalization
    # freqs(t) = freqs(0) * exp(growth_rate * t) / sum(...)
    assert initial_condition.shape == growth_rate_vector.shape, print('mismatching lengths!')
    unnormalized_freqs = initial_condition * jnp.exp(growth_rate_vector * pseudotime)
    return unnormalized_freqs / jnp.sum(unnormalized_freqs)


predict_clonal_fraction_timepoints = jax.vmap(predict_clonal_fractions, in_axes=(None, 0, None), out_axes=1)

def create_binomial_objective(cappseq_supporting_reads: jnp.array, cappseq_depths: jnp.array, alt_allele_matrix: pl.DataFrame, allele_count_matrix: pl.DataFrame, timepoints: jnp.array, fixed_initial_condition: jnp.array = None) -> callable:
    """
    Create a wrapper function for binomial_model that only depends on clonal_fractions.
    
    Parameters:
    cappseq_supporting_reads (pl.DataFrame): DataFrame containing supporting reads for each variant at each time point.
    cappseq_depths (pl.DataFrame): DataFrame containing depths for each variant at each time point.
    alt_allele_matrix (pl.DataFrame): DataFrame containing alt allele counts.
    allele_count_matrix (pl.DataFrame): DataFrame containing total allele counts.
    timepoints (jnp.array): Array of time points.
    fixed_initial_condition (jnp.array): Optional fixed initial condition. If provided, only fitness values are optimized.
    
    Returns:
    callable: A function that takes only clonal_fractions and returns the negative log-likelihood (for minimization).
    """
    def objective(params: jnp.array) -> float:
        n_clones = alt_allele_matrix.shape[1] - 1
        
        if fixed_initial_condition is not None:
            # Only optimizing fitness values
            fitness_vector = params
            initial_condition = fixed_initial_condition
        else:
            # Optimizing both fitness and initial condition
            fitness_vector = params[:n_clones - 1]
            initial_condition = params[n_clones - 1:]

        # Compute clonal fractions matrix (n_clones, n_timepoints)
        clonal_fractions = predict_clonal_fraction_timepoints(
            jnp.log(fitness_vector),  # Convert fitness to growth rate
            timepoints,
            initial_condition
        )

        vafs = compute_expected_cappseq_VAF(alt_allele_matrix, allele_count_matrix, clonal_fractions)

        # Linear scaling to avoid log(0) or log(1) issues while preserving gradients
        eps = 1e-7
        vafs = vafs * (1 - 2 * eps) + eps
        
        # Clamp depths to at least 1 to avoid zero-depth instability
        depths_int = jnp.maximum(cappseq_depths.astype(jnp.int32), 1)
        supporting_reads_int = cappseq_supporting_reads.astype(jnp.int32)
        log_binomial_probs = log_binomial_model(supporting_reads_int, depths_int, vafs)

        # Find one example where binomial_probs is -inf and print corresponding values
        mask = log_binomial_probs == -np.inf
        if np.any(mask):
            idxs = np.argwhere(mask)[0:10]
            for idx in idxs:
                variant_idx, timepoint_idx = idx
                print(f"Example where binomial_probs == -inf:")
                print(f"  VAF: {vafs[variant_idx, timepoint_idx]}")
                print(f"  Depth: {depths_int[variant_idx, timepoint_idx]}")
                print(f"  Supporting_reads: {supporting_reads_int[variant_idx, timepoint_idx]}")
        # Return negative log-likelihood for minimization
        return -jnp.sum(log_binomial_probs)
    
    # Return both value_and_grad and hessian for the optimizer
    return jax.value_and_grad(objective), jax.hessian(objective)


def create_independent_vaf_objective(cappseq_supporting_reads: jnp.array, cappseq_depths: jnp.array, alt_allele_matrix: pl.DataFrame, allele_count_matrix: pl.DataFrame, timepoints: jnp.array) -> callable:
    """
    Create objective function for independent optimization of clone frequencies at each time point.
    
    In this mode, we optimize clone frequencies separately for each time point without 
    assuming any growth model. This provides maximum flexibility but doesn't enforce
    temporal consistency.
    
    Parameters:
    cappseq_supporting_reads (jnp.array): Supporting reads for each variant at each time point.
    cappseq_depths (jnp.array): Depths for each variant at each time point.
    alt_allele_matrix (pl.DataFrame): DataFrame containing alt allele counts.
    allele_count_matrix (pl.DataFrame): DataFrame containing total allele counts.
    timepoints (jnp.array): Array of time points (not used in independent mode, kept for consistency).
    
    Returns:
    callable: A function that takes clone frequencies for all time points and returns negative log-likelihood.
    """
    def objective(params: jnp.array) -> float:
        n_clones = alt_allele_matrix.shape[1] - 1
        n_timepoints = len(timepoints)
        
        # Reshape params to (n_timepoints, n_clones)
        # Each row is the clone frequency distribution for that time point
        clonal_fractions = params.reshape((n_timepoints, n_clones))
        
        # Transpose to (n_clones, n_timepoints) for compute_expected_cappseq_VAF
        clonal_fractions_T = clonal_fractions.T
        
        # Compute VAFs for all time points
        vafs = compute_expected_cappseq_VAF(alt_allele_matrix, allele_count_matrix, clonal_fractions_T)
        
        # Linear scaling to avoid log(0) or log(1) issues while preserving gradients
        eps = 1e-7
        vafs = vafs * (1 - 2 * eps) + eps
        
        # Clamp depths to at least 1 to avoid zero-depth instability
        depths_int = jnp.maximum(cappseq_depths.astype(jnp.int32), 1)
        supporting_reads_int = cappseq_supporting_reads.astype(jnp.int32)
        log_binomial_probs = log_binomial_model(supporting_reads_int, depths_int, vafs)
        
        # Return negative log-likelihood for minimization
        return -jnp.sum(log_binomial_probs)
    
    # Return both value_and_grad and hessian for the optimizer
    return jax.value_and_grad(objective), jax.hessian(objective)


def setup_ctDNA_model(
    use_fitness_model: bool,
    cappseq_supporting_reads: jnp.ndarray,
    cappseq_depths: jnp.ndarray,
    alt_allele_matrix: pl.DataFrame,
    allele_count_matrix: pl.DataFrame,
    pseudotime_points: jnp.ndarray,
    n_clones: int,
    fixed_ic: jnp.ndarray = None,
) -> tuple:
    """
    Set up the ctDNA model for optimization, returning the objective, hessian, initial guess, bounds, constraints, and fixed initial condition.

    Args:
        use_fitness_model (bool): If True, use fitness-based optimization; otherwise, optimize clone frequencies independently per time point.
        cappseq_supporting_reads (jnp.ndarray): Supporting reads for each variant at each time point.
        cappseq_depths (jnp.ndarray): Depths for each variant at each time point.
        alt_allele_matrix (pl.DataFrame): DataFrame containing alt allele counts.
        allele_count_matrix (pl.DataFrame): DataFrame containing total allele counts.
        pseudotime_points (jnp.ndarray): Array of pseudotime points.
        n_clones (int): Number of clones.
        fixed_ic (jnp.ndarray, optional): Fixed initial condition. If None, both fitness and initial condition are optimized.

    Returns:
        tuple: (binomial_objective, binomial_hessian, initial_guess, bounds, constraints, fixed_ic)
            - binomial_objective: Objective function for optimization.
            - binomial_hessian: Hessian of the objective function.
            - initial_guess: Initial guess for the optimizer.
            - bounds: Bounds for the optimizer.
            - constraints: Constraints for the optimizer.
            - fixed_ic: Fixed initial condition (if used), else None.
    """
    if use_fitness_model:
        # MODE 1: Fitness-based optimization (existing behavior)
        # Optional: Fix initial condition (set to None to optimize both fitness and initial condition)
        
        binomial_objective, binomial_hessian = create_binomial_objective(
            cappseq_supporting_reads, cappseq_depths, alt_allele_matrix, allele_count_matrix, 
            pseudotime_points, fixed_initial_condition=fixed_ic
        )

        if fixed_ic is not None:
            # Only optimizing fitness values
            initial_guess = jnp.ones(n_clones - 1)
            bounds = [(0.5, 2) for _ in range(n_clones - 1)]
            constraints = None  # No constraints needed when only optimizing fitness
        else:
            # Optimizing both fitness and initial condition
            initial_fitness = jnp.ones(n_clones - 1)
            initial_freqs = jnp.ones(n_clones) / n_clones
            initial_guess = jnp.concatenate([initial_fitness, initial_freqs])
            bounds = [(0.5, 2) for _ in range(n_clones - 1)] + [(1e-6, 1.0) for _ in range(n_clones)]
            
            # Constraint: sum of initial_freqs == 1 (simplex constraint)
            def simplex_constraint(x):
                freqs = x[n_clones - 1:]
                return jnp.sum(freqs) - 1
                
            def simplex_constraint_jac(x):
                # Gradient w.r.t fitness is 0
                # Gradient w.r.t freqs is 1
                grad = jnp.zeros_like(x)
                grad = grad.at[n_clones - 1:].set(1.0)
                return grad
            
            def simplex_constraint_hess(x, v):
                # Linear constraint: Hessian is all zeros
                # v is the Lagrange multiplier (not used since Hessian is zero)
                return np.zeros((len(x), len(x)))
            
            constraints = {'type': 'eq', 'fun': simplex_constraint, 'jac': simplex_constraint_jac, 'hess': simplex_constraint_hess}
    else:
        # MODE 2: Independent per-timepoint optimization
        binomial_objective, binomial_hessian = create_independent_vaf_objective(
            cappseq_supporting_reads, cappseq_depths, alt_allele_matrix, allele_count_matrix, 
            pseudotime_points
        )
        
        # Initial guess: uniform frequencies for each time point
        # Shape: (n_timepoints, n_clones) flattened
        initial_guess = jnp.ones(len(pseudotime_points) * n_clones) / n_clones
        
        # Bounds: each frequency between 1e-6 and 1.0
        bounds = [(1e-6, 1.0) for _ in range(len(pseudotime_points) * n_clones)]
        

        def make_simplex_constraint(timepoint_idx):
                def simplex_constraint(x):
                    # Extract frequencies for this time point
                    start_idx = timepoint_idx * n_clones
                    end_idx = (timepoint_idx + 1) * n_clones
                    freqs = x[start_idx:end_idx]
                    return jnp.sum(freqs) - 1
                
                def simplex_constraint_jac(x):
                    grad = jnp.zeros_like(x)
                    start_idx = timepoint_idx * n_clones
                    end_idx = (timepoint_idx + 1) * n_clones
                    grad = grad.at[start_idx:end_idx].set(1.0)
                    return grad
                
                def simplex_constraint_hess(x, v):
                    return np.zeros((len(x), len(x)))
                
                return {'type': 'eq', 'fun': simplex_constraint, 'jac': simplex_constraint_jac, 'hess': simplex_constraint_hess}
        
        # Constraints: for each time point, frequencies must sum to 1
        constraints = []
        for t in range(len(pseudotime_points)):            
            constraints.append(make_simplex_constraint(t))
    return binomial_objective, binomial_hessian, initial_guess, bounds, constraints, fixed_ic


def optimize_parameters(
    binomial_objective: callable,
    initial_guess: np.ndarray,
    bounds: list,
    constraints: list = None,
    n_restarts: int = 10,
    random_seed: int = None
) -> float:
    """
    Optimize parameters for the ctDNA model using multiple random restarts.

    Args:
        binomial_objective (callable): The objective function to minimize.
        initial_guess (np.ndarray): Initial guess for the optimizer.
        bounds (list): Bounds for the optimizer.
        constraints (list, optional): Constraints for the optimizer. Defaults to None.
        n_restarts (int, optional): Number of random restarts. Defaults to 10.
        random_seed (int, optional): Random seed for reproducibility. Defaults to 42.

    Returns:
        scipy.optimize.OptimizeResult: The best optimization result found.
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    best_result = None
    for _ in range(n_restarts):
        initial_guess_perturbed = initial_guess * (1 + 0.1 * np.random.randn(len(initial_guess)))
        result = minimize(
            binomial_objective,
            initial_guess_perturbed,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            jac=True,
            options={'ftol': 1e-9, 'maxiter': 1000}
        )
        if best_result is None or result.fun < best_result.fun:
            best_result = result

    return best_result


def run_optimization_diagnostics(
    result,
    binomial_objective: callable,
    initial_guess: np.ndarray
) -> None:
    """
    Print diagnostics and summary information about the optimization result.

    Args:
        result: The optimization result object returned by scipy.optimize.minimize.
        binomial_objective (callable): The objective function used for optimization.
        initial_guess (np.ndarray): The initial guess provided to the optimizer.

    Returns:
        None
    """
    # Check optimization success and diagnostics
    if not result.success:
        print("Optimization did not converge:", result.message)
    else:
        print("Optimization converged successfully.")

    # Evaluate the objective at the initial guess and at the optimized parameters
    initial_obj = binomial_objective(initial_guess)
    optimized_obj = binomial_objective(result.x)
    print(f"Objective at initial guess: {initial_obj}")
    print(f"Objective at optimized parameters: {optimized_obj}")
    print(f"Objective improvement: {initial_obj[0] - optimized_obj[0]}")

    # Check if the optimizer actually changed the parameters
    param_diff = np.linalg.norm(result.x - initial_guess)
    print(f"L2 norm of parameter change: {param_diff}")

    # If the improvement is very small, consider checking gradients or constraints
    if param_diff < 1e-4 or abs(initial_obj[0] - optimized_obj[0]) < 1e-4:
        print("Warning: Optimization made little progress. Check if the objective is sensitive to parameters, if gradients are correct, or if constraints are too restrictive.")
    print("Optimization result:")
    print(result)

    return None


def preprocessing(
    cappseq_dir: str,
    df_alt_file: str,
    df_dp_file: str,
    cell_assignments_file: str,
    copy_numbers_file: str,
    region_name_file: str
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, int]:
    """
    Preprocess input data for downstream analysis by loading and filtering CAPP-Seq and single-cell DNA variant data.
    
    Args:
        cappseq_dir (str): Path to the directory containing CAPP-Seq data tables.
        df_alt_file (str): Path to the file containing alternative allele counts for single-cell DNA data.
        df_dp_file (str): Path to the file containing total allele counts (depth) for single-cell DNA data.
        cell_assignments_file (str): Path to the file with cell-to-clone assignment information.
        copy_numbers_file (str): Path to the file with copy number information for each cell.
        region_name_file (str): Path to the file with region names for each variant.
    
    Returns:
        tuple: A tuple containing:
            - cappseq_depths (jnp.ndarray): Depth (total reads) for each variant at each time point in CAPP-Seq data.
            - cappseq_supporting_reads (jnp.ndarray): Supporting reads (alt allele reads) for each variant at each time point.
            - cappseq_vafs (jnp.ndarray): Variant allele frequencies for each variant at each time point.
            - pseudotime_points (jnp.ndarray): Array of pseudotime points corresponding to CAPP-Seq samples.
            - n_clones (int): Number of clones inferred from single-cell DNA data.
            - all_variants (list[str]): List of all variant IDs found across CAPP-Seq samples.
            - alt_allele_matrix (pl.DataFrame): Filtered alternative allele count matrix from scDNA-seq. Contains a first column 'variant' to idnetify the variant.
            - allele_count_matrix (pl.DataFrame): Filtered total allele count matrix from scDNA-seq.
    """
    cappseq_tables, pseudotime_points = load_data(cappseq_dir)
    
    all_variants = get_cappseq_variants(cappseq_tables)
    alt_allele_matrix, allele_count_matrix = get_allele_matrices(
        file_names=(df_alt_file, df_dp_file, cell_assignments_file, copy_numbers_file, region_name_file)
    )

    alt_allele_matrix, allele_count_matrix = filter_scDNA_df_to_cappseq_variants(
        alt_allele_matrix, allele_count_matrix, all_variants
    )

    scDNA_variants = alt_allele_matrix['variant'].to_list()
    cappseq_tables = filter_cappseq_tables_to_scDNA_variants(cappseq_tables, scDNA_variants)
    cappseq_depths, cappseq_supporting_reads, cappseq_vafs = convert_cappseq_data(cappseq_tables)

    n_clones = alt_allele_matrix.shape[1] - 1

    
    return cappseq_depths, cappseq_supporting_reads, cappseq_vafs, pseudotime_points, n_clones, all_variants, alt_allele_matrix, allele_count_matrix


def plot_fish(
    fish_plot_path: str,
    times: jnp.ndarray,
    predicted_fractions: jnp.ndarray,
    n_clones: int,
    title: str,
    most_recent_time_point: float = None,
) -> None:
    """
    Create and save a fish plot visualization of clonal evolution over time.
    
    A fish plot displays the relative abundance of different clones over time using
    a stacked area plot with symmetric baseline. The plot shows how clone populations
    evolve, with each clone represented by a different colored area.
    
    Parameters:
    fish_plot_path (str): Path where the fish plot image will be saved.
    use_fitness_model (bool): If True, indicates fitness-based model was used; 
        if False, indicates independent per-timepoint optimization. This affects 
        the plot title but not the visualization itself.
    times (jnp.ndarray): Array of time points for the x-axis. For fitness models,
        this is typically a continuous range; for independent optimization, these
        are the discrete pseudotime points.
    predicted_fractions (jnp.ndarray): Predicted clone fractions over time.
        Shape: (n_clones, n_timepoints). Each column should sum to 1.0.
    n_clones (int): Number of clones to display in the plot.
    title (str): Title for the plot.
    most_recent_time_point (float, optional): Time point at which to draw a vertical 
        dashed line. After this point, the fish plot will fade out continuously.
        If None, no line is drawn and no fade-out is applied.
    
    Returns:
    None: The function saves the plot to the specified path and does not return a value.
    
    Notes:
    - The plot uses a symmetric baseline ('sym') which centers the stacked areas
      around the midpoint for better visual balance.
    - Y-axis labels are shifted to start from 0 for easier interpretation.
    - Clone 0 (typically the healthy/reference clone) is excluded from the plot
      by using predicted_fractions[1:].
    - The plot is saved at 300 DPI for high-quality output.
    - If most_recent_time_point is provided, a vertical dashed line is drawn at that
      time point and the plot fades out after it.
    """
    
    fig, ax = plt.subplots(figsize=(14, 7), facecolor='white')
    
    # If most_recent_time_point is provided, split the data and apply fade-out
    if most_recent_time_point is not None:
        # Find the index where times >= most_recent_time_point
        split_idx = np.searchsorted(times, most_recent_time_point)
        
        # Get the default color cycle to use consistent colors
        prop_cycle = plt.rcParams['axes.prop_cycle']
        colors = prop_cycle.by_key()['color']
        
        # Plot the part before most_recent_time_point with full opacity
        polycollections = None
        if split_idx > 0:
            polycollections = ax.stackplot(times[:split_idx+1], predicted_fractions[1:, :split_idx+1], 
                        labels=[f"Clone {i+1}" for i in range(n_clones-1)], 
                        baseline='sym', alpha=1.0)
            # Extract the colors used by stackplot
            used_colors = [poly.get_facecolor()[0] for poly in polycollections]
        
        # Plot the part after most_recent_time_point with fade-out effect
        if split_idx < len(times) - 1:
            # Calculate alpha values that fade from 1.0 to 0.0
            n_fade_points = len(times) - split_idx
            alpha_values = np.linspace(1.0, 0.0, n_fade_points)
            
            # If we didn't plot the first part, get colors from the default cycle
            if polycollections is None:
                used_colors = colors[:n_clones-1]
            
            # Plot each segment with decreasing alpha, using the same colors
            for i in range(n_fade_points - 1):
                time_segment = times[split_idx + i:split_idx + i + 2]
                fraction_segment = predicted_fractions[1:, split_idx + i:split_idx + i + 2]
                ax.stackplot(time_segment, fraction_segment, 
                           colors=used_colors, baseline='sym', alpha=alpha_values[i])
        
        if most_recent_time_point is not None:
            # Draw vertical dashed line at most_recent_time_point
            ax.axvline(x=most_recent_time_point, color='black', linestyle='--', 
                      linewidth=2, label='Last measurement')
    else:
        # Plot normally without fade-out
        ax.stackplot(times, predicted_fractions[1:], 
                    labels=[f"Clone {i+1}" for i in range(n_clones-1)], 
                    baseline='sym')
    
    current_ylim = ax.get_ylim()
    y_range = current_ylim[1] - current_ylim[0]
    ax.set_ylim(current_ylim[0], current_ylim[1])
    # Create custom tick labels that start from 0
    y_ticks = ax.get_yticks()
    shifted_labels = [f'{abs(tick - current_ylim[0]):.2f}' if tick >= current_ylim[0] else '' for tick in y_ticks]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(shifted_labels)
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), prop={'size': 14, 'weight': 'semibold'}, labelcolor='#1D3557')
    
    plt.title(title, fontsize=16, fontweight='semibold', pad=10, color='#1D3557')
    plt.xlabel("Pseudotime", fontsize=16, fontweight='semibold', labelpad=10, color='#1D3557')
    plt.ylabel("Relative Abundance", fontsize=16, fontweight='semibold', labelpad=10, color='#1D3557')
    plt.tick_params(axis='both', which='major', labelsize=14)
    plt.tight_layout()
    plt.savefig(fish_plot_path, dpi=300)


def plot_fitness_values(mean_fitness_vector: jnp.ndarray, fitness_plot_path: str, times: jnp.ndarray, last_measurement: float):
    """
    Plot the mean fitness values over time.

    Args:
        fitness_vector (jnp.ndarray): Array of mean fitness values corresponding to times.
        fitness_plot_path (str): Path to save the plot.
        times (jnp.ndarray): Array of time points.
        last_measurement (float): Time point of the last measurement to draw a vertical line.
    """
    fig, ax = plt.subplots(figsize=(14, 7), facecolor='white')
    
    ax.plot(times, mean_fitness_vector, color='#E63946', linewidth=3, label='Mean Fitness')
    
    if last_measurement is not None:
        ax.axvline(x=last_measurement, color='black', linestyle='--', linewidth=2, label='Last measurement')
    ax.axhline(y=1, color='#457B9D', linestyle=':', linewidth=2, label='Neutral fitness (healthy population)')

    plt.title("Mean Fitness Over Time", fontsize=16, fontweight='semibold', pad=10, color='#1D3557')
    plt.xlabel("Pseudotime", fontsize=16, fontweight='semibold', labelpad=10, color='#1D3557')
    plt.ylabel("Mean Fitness", fontsize=16, fontweight='semibold', labelpad=10, color='#1D3557')
    plt.tick_params(axis='both', which='major', labelsize=14)
    ax.set_ylim(0.8, 1.2)
    
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), prop={'size': 14, 'weight': 'semibold'}, labelcolor='#1D3557')
    
    plt.tight_layout()
    plt.savefig(fitness_plot_path, dpi=300)


def generate_fish_plot(fish_plot_path: str,
    use_fitness_model: bool,
    optimized_params: jnp.ndarray,
    pseudotime_points: jnp.ndarray,
    n_clones: int,
    fixed_ic: jnp.ndarray,
    last_measurement: int = None,
) -> None:
    """
    Generate a fish plot based on the optimized parameters from the ctDNA model.
    Args:
        fish_plot_path (str): Path to save the fish plot image.
        use_fitness_model (bool): If True, use fitness-based optimization; otherwise, optimize clone frequencies independently per time point.
        result: The optimization result object returned by scipy.optimize.minimize.
        pseudotime_points (jnp.ndarray): Array of pseudotime points.
        n_clones (int): Number of clones.
        fixed_ic (jnp.ndarray, optional): Fixed initial condition. If None, both fitness and initial condition were optimized.
        last_measurement (int): The last time point where measurements were taken.
    """

    if use_fitness_model:
        # MODE 1: Extract fitness and initial condition
        if fixed_ic is not None:
            # Only fitness was optimized
            optimized_fitness = optimized_params
            optimized_initial_condition = fixed_ic
        else:
            # Both fitness and initial condition were optimized
            optimized_fitness = optimized_params[:n_clones - 1]
            optimized_initial_condition = optimized_params[n_clones - 1:]
        
        print("Optimized fitness values (relative to clone 1):", [1.0] + list(optimized_fitness))
        print("Optimized initial frequencies:", optimized_initial_condition)
    else:
        # MODE 2: Extract independent frequencies for each time point
        # Reshape to (n_timepoints, n_clones)
        optimized_freqs_per_time = optimized_params.reshape((len(pseudotime_points), n_clones))
        print("Optimized frequencies per time point:")
        for t, freqs in enumerate(optimized_freqs_per_time):
            print(f"  Time {pseudotime_points[t]}: {freqs}")

    # Generate fish plot
    if use_fitness_model:
        # MODE 1: Use fitness model to predict fractions over continuous time
        # optimized_fitness = jnp.array([2.0, 0.5])
        # Predict fractions over time
        full_fitness = jnp.concatenate([jnp.array([1]), optimized_fitness])
        times = jnp.linspace(0, jnp.max(jnp.array(pseudotime_points)), 500)
        
        # Calculate fractions: f_i(t) = f_i(0) * exp(s_i * t) / sum_j(f_j(0) * exp(s_j * t))
        pop_sizes = optimized_initial_condition[:, None] * jnp.exp(full_fitness[:, None] * times[None, :])
        predicted_fractions = pop_sizes / jnp.sum(pop_sizes, axis=0)
        print(f'Predicted fractions are: {predicted_fractions}')

        mean_fitness_values = full_fitness @ predicted_fractions

        fitness_plot_path = Path(fish_plot_path).parent / "fitness_plot_reconstructed.png"
        plot_fitness_values(mean_fitness_values, fitness_plot_path, times, last_measurement)
    else:
        # MODE 2: Use independent frequencies, interpolate for visualization
        times = jnp.array(pseudotime_points)
        predicted_fractions = optimized_freqs_per_time.T  # (n_clones, n_timepoints)
        print(f'Optimized fractions are: {predicted_fractions}')
    
    plot_fish(fish_plot_path, times, predicted_fractions, n_clones, f"Fish Plot of Predicted Clonal Evolution ({'Fitness Model' if use_fitness_model else 'Independent Optimization'})", last_measurement)


def plot_deviations_from_observed_vafs(
    deviations_from_observed_vaf_plot: str,
    use_fitness_model: bool,
    result,
    pseudotime_points: jnp.ndarray,
    n_clones: int,
    alt_allele_matrix: pl.DataFrame,
    allele_count_matrix: pl.DataFrame,
    cappseq_vafs: jnp.ndarray,
    fixed_ic: jnp.ndarray = None
) -> None:
    """
    Plot deviations between observed and expected VAFs based on optimized parameters.
    Args:
        deviations_from_observed_vaf_plot (str): Path to save the deviation plot.
        use_fitness_model (bool): If True, use fitness-based optimization; otherwise, optimize clone frequencies independently per time point.
        result: The optimization result object returned by scipy.optimize.minimize.
        pseudotime_points (jnp.ndarray): Array of pseudotime points.
        n_clones (int): Number of clones.
        alt_allele_matrix (pl.DataFrame): DataFrame containing alt allele counts.
        allele_count_matrix (pl.DataFrame): DataFrame containing total allele counts.
        cappseq_vafs (jnp.ndarray): Observed VAFs from CAPP-Seq data.
        fixed_ic (jnp.ndarray, optional): Fixed initial condition. If None, both fitness and initial condition were optimized.
    """
    optimized_params = result.x
    
    # Extract parameters based on optimization mode
    if use_fitness_model:
        # MODE 1: Extract fitness and initial condition
        if fixed_ic is not None:
            optimized_fitness = optimized_params
            optimized_initial_condition = fixed_ic
        else:
            optimized_fitness = optimized_params[:n_clones - 1]
            optimized_initial_condition = optimized_params[n_clones - 1:]
        
        # Calculate predicted VAFs at observed time points
        full_fitness = jnp.concatenate([jnp.array([1]), optimized_fitness])
        times_obs = jnp.array(pseudotime_points) - 1
        pop_sizes_obs = optimized_initial_condition[:, None] * jnp.exp(full_fitness[:, None] * times_obs[None, :])
        predicted_fractions_obs = pop_sizes_obs / jnp.sum(pop_sizes_obs, axis=0)
    else:
        # MODE 2: Extract independent frequencies for each time point
        optimized_freqs_per_time = optimized_params.reshape((len(pseudotime_points), n_clones))
        predicted_fractions_obs = optimized_freqs_per_time.T  # (n_clones, n_timepoints)
    
    # Extract genotype matrix (excluding the 'variant' column)
    A = allele_count_matrix.drop('variant').to_numpy()
    B = alt_allele_matrix.drop('variant').to_numpy()
    predicted_vafs = jnp.dot(B, predicted_fractions_obs) / jnp.dot(A, predicted_fractions_obs)
    
    vaf_deviations = predicted_vafs - cappseq_vafs
    print(vaf_deviations)
    
    # Create figure with enhanced size and styling
    fig, ax = plt.subplots(figsize=(14, 7), facecolor='white')
    
    # Prepare data for boxplot
    boxplot_data = [vaf_deviations[~jnp.isnan(vaf_deviations[:, i]), i] for i in range(len(pseudotime_points))]
    labels = [f"P{pseudotime_points[i]}" for i in range(len(pseudotime_points))]
    
    # Create boxplot with enhanced styling
    bp = ax.boxplot(boxplot_data, 
                    labels=labels,
                    patch_artist=True,
                    widths=0.6,
                    showfliers=True,
                    notch=False,
                    medianprops=dict(color='#DF413E', linewidth=2.5),
                    boxprops=dict(facecolor='#64A9A9', alpha=0.7, edgecolor='#5E9B9B', linewidth=1.5),
                    whiskerprops=dict(color='#64B7B7', linewidth=1.5),
                    capprops=dict(color='#64B7B7', linewidth=1.5),
                    flierprops=dict(marker='o', markerfacecolor='#F1FAEE', markeredgecolor='#64B7B7', 
                                   markersize=6, alpha=0.6))
    
    # Add reference line at y=0 with enhanced styling
    
    # Enhanced grid
    ax.set_axisbelow(True)
    
    # Styling and labels with larger, more readable fonts
    ax.set_title("Deviation of Predicted VAF from Observed VAF per Timepoint", 
                fontsize=18, fontweight='bold', pad=20, color='#1D3557')
    ax.set_xlabel("Pseudotime Point", fontsize=16, fontweight='semibold', labelpad=10, color='#1D3557')
    ax.set_ylabel("Predicted VAF - Observed VAF", fontsize=16, fontweight='semibold', labelpad=10, color='#1D3557')
    
    # Enhanced tick parameters
    ax.tick_params(axis='both', which='major', labelsize=13, colors='#1D3557', width=1.5, length=6)
    ax.tick_params(axis='x', rotation=0)
    
    # Add subtle background color
    ax.set_facecolor('#F8F9FA')
    
    # Enhance spines
    for spine in ax.spines.values():
        spine.set_edgecolor('#1D3557')
        spine.set_linewidth(1.5)
    
    # Set y-axis limits
    # ax.set_ylim(-0.3, 0.3)
    
    plt.tight_layout()
    plt.savefig(deviations_from_observed_vaf_plot, dpi=300, bbox_inches='tight', facecolor='white')


def run_model(
    use_fitness_model: bool,
    cappseq_supporting_reads: jnp.ndarray,
    cappseq_depths: jnp.ndarray,
    alt_allele_matrix: pl.DataFrame,
    allele_count_matrix: pl.DataFrame,
    pseudotime_points: jnp.ndarray,
    cappseq_vafs: jnp.ndarray,
    fixed_ic: jnp.ndarray,
    fish_plot_path: str,
    vaf_deviations_path: str,
    random_seed: int,
    n_restarts: int = 1,
    predict: int = 0
) -> None:
    """
    Run the complete ctDNA model workflow including setup, optimization, and visualization.
    
    This function orchestrates the entire modeling process: it sets up the objective function,
    optimizes model parameters, runs diagnostics, generates a fish plot showing clonal evolution,
    and plots deviations between observed and predicted VAFs.
    
    Args:
        use_fitness_model (bool): If True, use fitness-based optimization with growth model;
            if False, optimize clone frequencies independently for each time point.
        cappseq_supporting_reads (jnp.ndarray): Supporting reads for each variant at each time point.
            Shape: (n_variants, n_timepoints).
        cappseq_depths (jnp.ndarray): Sequencing depths for each variant at each time point.
            Shape: (n_variants, n_timepoints).
        alt_allele_matrix (pl.DataFrame): DataFrame containing alternative allele counts from scDNA-seq.
            First column should be 'variant', remaining columns represent clones.
        allele_count_matrix (pl.DataFrame): DataFrame containing total allele counts from scDNA-seq.
            First column should be 'variant', remaining columns represent clones.
        pseudotime_points (jnp.ndarray): Array of pseudotime points corresponding to CAPP-Seq samples.
        cappseq_vafs (jnp.ndarray): Observed variant allele frequencies from CAPP-Seq data.
            Shape: (n_variants, n_timepoints).
        fixed_ic (jnp.ndarray, optional): Fixed initial condition (clone frequencies at t=0).
            If None, initial condition will be optimized. Defaults to None.
        n_restarts (int, optional): Number of random restarts for optimization. Defaults to 10.
        random_seed (int, optional): Random seed for reproducibility. Defaults to 42.
        fish_plot_path (str, optional): Path to save the fish plot visualization.
        vaf_deviations_path (str, optional): Path to save the VAF deviations boxplot.
        predict (int): Take the number of pseutotime points to predict the clonal trajectories into the future.
    
    Returns:
        None: This function produces plots and prints diagnostics but does not return values.
    """


    n_clones = allele_count_matrix.shape[1]-1

    binomial_objective, binomial_hessian, initial_guess, bounds, constraints, fixed_ic = setup_ctDNA_model(
        use_fitness_model=use_fitness_model,
        cappseq_supporting_reads=cappseq_supporting_reads,
        cappseq_depths=cappseq_depths,
        alt_allele_matrix=alt_allele_matrix,
        allele_count_matrix=allele_count_matrix,
        pseudotime_points=pseudotime_points,
        n_clones=n_clones,
        fixed_ic=fixed_ic
    )

    result = optimize_parameters(
        binomial_objective=binomial_objective,
        initial_guess=initial_guess,
        bounds=bounds,
        constraints=constraints,
        n_restarts=n_restarts,
        random_seed=random_seed
    )

    run_optimization_diagnostics(
        result=result,
        binomial_objective=binomial_objective,
        initial_guess=initial_guess
    )


    generate_fish_plot(
        fish_plot_path,
        use_fitness_model,
        result.x,
        jnp.concatenate([pseudotime_points, jnp.max(pseudotime_points) + jnp.arange(1, predict + 1)]),
        n_clones,
        fixed_ic,
        jnp.max(pseudotime_points) if predict > 0 else None   
    )

    plot_deviations_from_observed_vafs(
        vaf_deviations_path,
        use_fitness_model,
        result,
        pseudotime_points,
        n_clones,
        alt_allele_matrix,
        allele_count_matrix,
        cappseq_vafs,
        fixed_ic
    )

if __name__ == "__main__":
    df_alt_file = '/cluster/work/bewi/members/jgawron/INTeRCePT/pipeline_output/mondrian/test/libraries/GFB-14191/dna/variants/demultiplexed/GFB-14191.filtered.0_variants_RD.csv'
    df_dp_file = '/cluster/work/bewi/members/jgawron/INTeRCePT/pipeline_output/mondrian/test/libraries/GFB-14191/dna/variants/demultiplexed/GFB-14191.filtered.0_variants_DP.csv'
    cell_assignments_file = '/cluster/work/bewi/members/jgawron/INTeRCePT/pipeline_output/mondrian/test/patients/PID2236/G2022_498/GFB-14191/COMPASS/PID2236.G2022_498.GFB-14191.genes.COMPASS_cellAssignments.tsv'
    copy_numbers_file = '/cluster/work/bewi/members/jgawron/INTeRCePT/pipeline_output/mondrian/test/patients/PID2236/G2022_498/GFB-14191/dna/read_depth/PID2236.G2022_498.GFB-14191.read_depths_COMPASS_clustering_denoised_pseudobulk.clonal_copy_numbers.csv'
    region_name_file = '/cluster/work/bewi/members/jgawron/INTeRCePT/pipeline_output/mondrian/test/patients/PID2236/G2022_498/GFB-14191/dna/variants/PID2236.G2022_498.GFB-14191.variants.COMPASS.filtered.csv'
    cappseq_dir = '/cluster/work/bewi/members/jgawron/INTeRCePT/analyses/cappseq/'

    plot = False
    # Flag to control optimization mode:
    # True: Optimize fitness values and initial conditions using growth model
    # False: Optimize clone frequencies independently for each time point
    use_fitness_model = True


    cappseq_depths, cappseq_supporting_reads, cappseq_vafs, pseudotime_points, n_clones, all_variants, alt_allele_matrix, allele_count_matrix   = preprocessing(
        cappseq_dir,
        df_alt_file,
        df_dp_file,
        cell_assignments_file,
        copy_numbers_file,
        region_name_file
        )

    if plot:
        plot_cappseq_vafs(cappseq_vafs, pseudotime_points, '/cluster/work/bewi/members/jgawron/INTeRCePT/analyses/cappseq/cappseq_vafs_over_pseudotime.png')


    # Optimize over fitness_vector and initial_condition

    fixed_ic = None # jnp.array([278/(278+16+1558), 16/(278+16+1558), 1558/(278+16+1558)])

    run_model(
        use_fitness_model = use_fitness_model,
        cappseq_supporting_reads=cappseq_supporting_reads,
        cappseq_depths=cappseq_depths,
        alt_allele_matrix=alt_allele_matrix,
        allele_count_matrix=allele_count_matrix,
        pseudotime_points=pseudotime_points,
        cappseq_vafs=cappseq_vafs,
        fixed_ic=fixed_ic,
        fish_plot_path='/cluster/work/bewi/members/jgawron/INTeRCePT/analyses/cappseq/fish_plot.png',
        vaf_deviations_path='/cluster/work/bewi/members/jgawron/INTeRCePT/analyses/cappseq/vaf_deviations_boxplot.png',
        random_seed=42,
        n_restarts=10,
    )
