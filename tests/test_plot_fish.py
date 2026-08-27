import matplotlib
matplotlib.use('Agg')
from inscite_py.model.plot_fish import (
    get_cappseq_variants,
    filter_scDNA_df_to_cappseq_variants,
    filter_cappseq_tables_to_scDNA_variants,
    convert_cappseq_data,
    create_independent_vaf_objective,
    setup_ctDNA_model,
    optimize_parameters,
    run_optimization_diagnostics,
    plot_cappseq_vafs,
    plot_fish,
    plot_fitness_values,
    generate_fish_plot,
    plot_deviations_from_observed_vafs,
    preprocessing,
    run_model,
    create_binomial_objective,
    predict_clonal_fractions,
    predict_clonal_fraction_timepoints
)
from inscite_py.model.get_A_matrix import get_allele_matrices

import polars as pl
from scipy.stats import binom
import jax.numpy as jnp
import pytest
from unittest.mock import MagicMock, patch




def test_predict_clonal_fractions_uniform():
    # 2 clones, growth_rate = [0], pseudotime = 0, initial_condition = [0.5, 0.5]
    growth_rate_vector = jnp.array([0])
    pseudotime = 0.0
    initial_condition = jnp.array([0.5, 0.5])
    result = predict_clonal_fractions(growth_rate_vector, pseudotime, initial_condition)
    assert jnp.allclose(result, jnp.array([0.5, 0.5]), atol=1e-6)

def test_predict_clonal_fractions_different_growth_rates():
    # 2 clones, growth_rate = [log(2)], pseudotime = 1, initial_condition = [0.5, 0.5]
    fitness_vector = jnp.array([2.0])
    growth_rate_vector = jnp.log(fitness_vector)
    pseudotime = 1.0
    initial_condition = jnp.array([0.5, 0.5])
    result = predict_clonal_fractions(growth_rate_vector, pseudotime, initial_condition)
    # Clone 1: 0.5 * exp(0) = 0.5
    # Clone 2: 0.5 * exp(log(2)*1) = 1.0
    # Fractions: [0.5, 1.0] / 1.5 = [1/3, 2/3]
    assert jnp.allclose(result, jnp.array([1/3, 2/3]), atol=1e-6)

def test_predict_clonal_fractions_timepoints():
    # 2 clones, fitness = [2.0], pseudotimes = [0,1,2], initial_condition = [0.5, 0.5]
    fitness_vector = jnp.array([2.0])
    growth_rate_vector = jnp.log(fitness_vector)
    pseudotimes = jnp.array([0.0, 1.0, 2.0])
    initial_condition = jnp.array([0.5, 0.5])
    result = predict_clonal_fraction_timepoints(growth_rate_vector, pseudotimes, initial_condition)
    # At t=0: [0.5, 0.5], t=1: [1/3, 2/3], t=2: [1/5, 4/5]
    expected = jnp.array([
        [0.5, 1/3, 1/5],
        [0.5, 2/3, 4/5]
    ])
    assert jnp.allclose(result, expected, atol=1e-6)

def test_predict_clonal_fractions_multiple_clones():
    # 3 clones, fitness = [2.0, 0.5], pseudotime = 1, initial_condition = [1/3, 1/3, 1/3]
    fitness_vector = jnp.array([2.0, 0.5])
    growth_rate_vector = jnp.log(fitness_vector)
    pseudotime = 1.0
    initial_condition = jnp.array([1/3, 1/3, 1/3])
    result = predict_clonal_fractions(growth_rate_vector, pseudotime, initial_condition)
    # Clone 1: 1/3 * exp(0) = 1/3
    # Clone 2: 1/3 * exp(log(2)) = 2/3
    # Clone 3: 1/3 * exp(log(0.5)) = 1/6
    # Sum: 1/3 + 2/3 + 1/6 = 2/6 + 4/6 + 1/6 = 7/6
    # Fractions: [2/7, 4/7, 1/7]
    assert jnp.allclose(result, jnp.array([2/7, 4/7, 1/7]), atol=1e-6)



@pytest.mark.parametrize("growth_rate_vector, expected_neg_log_likelihood", [
    (jnp.array([1.0]), 3.112386795830576),
    (jnp.array([2.0]), -(binom.logpmf(1, 2, 0.25) + binom.logpmf(0, 2, 0.166666666666667) + binom.logpmf(0, 2, 0.25) + binom.logpmf(1, 2, 0.333333333333334)))
])
def test_binomial_objective(growth_rate_vector, expected_neg_log_likelihood):
    # Simple test case with 2 clones and 2 timepoints
    
    alt_allele_counts = pl.DataFrame({'variant': ['variant 1', 'variant 2'], 'clone 1': [1, 0],'clone 2': [0, 1]})
    total_allele_counts = pl.DataFrame({'variant': ['variant 1', 'variant 2'], 'clone 1': [2, 2],'clone 2': [2, 2]})
    cappseq_supporting_reads = jnp.array([[1, 0], [0, 1]])
    cappseq_depth = jnp.array([[2, 2], [2, 2]])
    timepoints = jnp.array([0.0, 1.0])
    
    # create_binomial_objective returns (objective_func, hessian_func)
    binomial_objective, _ = create_binomial_objective(
        cappseq_supporting_reads, 
        cappseq_depth, 
        alt_allele_counts, 
        total_allele_counts, 
        timepoints
    )
    
    # Test with initial_condition = [0.5, 0.5]
    initial_condition = jnp.array([0.5, 0.5])
    params = jnp.concatenate([growth_rate_vector, initial_condition])
    
    result, _ = binomial_objective(params) # Returns (val, grad)
    
    assert jnp.allclose(result, expected_neg_log_likelihood, atol=1e-6)

def test_load_data(tmp_path):
    from inscite_py.model.plot_fish import load_data
    
    # Create dummy files
    d = tmp_path / "cappseq_data"
    d.mkdir()
    
    # File 1: LYM004-P1.txt
    p1 = d / "LYM004-P1.txt"
    p1.write_text(
        "id_base\tref\talt\tAF\tdepth\tSupporting_reads\n"
        "chr1:100,A\tC\tT\t50%\t100\t50\n"
        "chr2:200,G\tA\tG\t25%\t200\t50\n"
    )
    
    # File 2: LYM004-P2.txt
    p2 = d / "LYM004-P2.txt"
    p2.write_text(
        "id_base\tref\talt\tAF\tdepth\tSupporting_reads\n"
        "chr1:100,A\tC\tT\t60%\t100\t60\n"
    )
    
    cappseq_tables, pseudotime_points = load_data(str(d))
    
    # Check pseudotime points
    # P1 -> 0, P2 -> 1
    # Sort order is guaranteed by load_data implementation
    assert jnp.allclose(pseudotime_points, jnp.array([0, 1]))
    
    # Check tables
    assert "LYM004-P1" in cappseq_tables
    assert "LYM004-P2" in cappseq_tables
    
    df1 = cappseq_tables["LYM004-P1"]
    # Check transformation of id_base
    # chr1:100,A with ref C and alt T -> chr1:100:C/T
    assert df1["id_base"][0] == "chr1:100:C/T"
    assert df1["AF"][0] == 0.5
    assert df1["depth"][0] == 100
    assert df1["Supporting_reads"][0] == 50
    
    df2 = cappseq_tables["LYM004-P2"]
    assert df2["id_base"][0] == "chr1:100:C/T"
    assert df2["AF"][0] == 0.6


@pytest.fixture
def sample_cappseq_tables():
    df1 = pl.DataFrame({
        "id_base": ["var1", "var2"],
        "depth": [100, 200],
        "Supporting_reads": [10, 20],
        "AF": [0.1, 0.1]
    })
    df2 = pl.DataFrame({
        "id_base": ["var2", "var3"],
        "depth": [300, 400],
        "Supporting_reads": [30, 40],
        "AF": [0.1, 0.1]
    })
    return {"P1": df1, "P2": df2}

def test_get_cappseq_variants(sample_cappseq_tables):
    variants = get_cappseq_variants(sample_cappseq_tables)
    assert set(variants) == {"var1", "var2", "var3"}

def test_filter_scDNA_df_to_cappseq_variants():
    alt_df = pl.DataFrame({
        "variant": ["var1", "var2", "var4"],
        "clone1": [1, 2, 3]
    })
    count_df = pl.DataFrame({
        "variant": ["var1", "var2", "var4"],
        "clone1": [10, 20, 30]
    })
    cappseq_variants = ["var1", "var2"]
    
    res_alt, res_count = filter_scDNA_df_to_cappseq_variants(alt_df, count_df, cappseq_variants)
    
    assert res_alt.shape[0] == 2
    assert set(res_alt["variant"].to_list()) == {"var1", "var2"}
    assert res_count.shape[0] == 2
    assert set(res_count["variant"].to_list()) == {"var1", "var2"}

def test_filter_cappseq_tables_to_scDNA_variants(sample_cappseq_tables):
    scDNA_variants = ["var2"]
    filtered = filter_cappseq_tables_to_scDNA_variants(sample_cappseq_tables, scDNA_variants)
    
    assert filtered["P1"].shape[0] == 1
    assert filtered["P1"]["id_base"][0] == "var2"
    assert filtered["P2"].shape[0] == 1
    assert filtered["P2"]["id_base"][0] == "var2"

def test_convert_cappseq_data(sample_cappseq_tables):
    depths, supports, vafs = convert_cappseq_data(sample_cappseq_tables)
    assert depths.shape == (3, 2)
    assert supports.shape == (3, 2)
    assert vafs.shape == (3, 2)
    assert jnp.isnan(depths).sum() > 0

def test_create_independent_vaf_objective():
    cappseq_supporting_reads = jnp.array([[10, 10], [20, 20]])
    cappseq_depths = jnp.array([[100, 100], [200, 200]])
    alt_allele_matrix = pl.DataFrame({"variant": ["v1", "v2"], "c1": [1, 1], "c2": [0, 0]})
    allele_count_matrix = pl.DataFrame({"variant": ["v1", "v2"], "c1": [1, 1], "c2": [1, 1]})
    timepoints = jnp.array([0, 1])
    
    obj, hess = create_independent_vaf_objective(
        cappseq_supporting_reads, cappseq_depths, alt_allele_matrix, allele_count_matrix, timepoints
    )
    
    params = jnp.array([0.5, 0.5, 0.5, 0.5])
    val, grad = obj(params)
    assert isinstance(val, jnp.ndarray) or isinstance(val, float)
    assert grad.shape == (4,)
    
    h = hess(params)
    assert h.shape == (4, 4)

def test_setup_ctDNA_model():
    cappseq_supporting_reads = jnp.zeros((2, 2))
    cappseq_depths = jnp.ones((2, 2))
    alt_allele_matrix = pl.DataFrame({"variant": ["v1"], "c1": [1], "c2": [0]})
    allele_count_matrix = pl.DataFrame({"variant": ["v1"], "c1": [1], "c2": [1]})
    pseudotime_points = jnp.array([0, 1])
    n_clones = 2
    
    # Test Mode 1: Fitness model
    obj, hess, guess, bounds, constr, fic = setup_ctDNA_model(
        True, cappseq_supporting_reads, cappseq_depths, alt_allele_matrix, allele_count_matrix, pseudotime_points, n_clones
    )
    assert guess.shape == (1 + 2,)
    assert len(bounds) == 3
    assert constr is not None
    
    # Test Mode 2: Independent
    obj, hess, guess, bounds, constr, fic = setup_ctDNA_model(
        False, cappseq_supporting_reads, cappseq_depths, alt_allele_matrix, allele_count_matrix, pseudotime_points, n_clones
    )
    assert guess.shape == (2 * 2,)
    assert len(bounds) == 4
    assert isinstance(constr, list)
    assert len(constr) == 2

def test_optimize_parameters():
    def mock_obj(x):
        return jnp.sum(x**2), 2*x
    
    initial_guess = jnp.array([1.0, 1.0])
    bounds = [(None, None), (None, None)]
    
    res = optimize_parameters(mock_obj, initial_guess, bounds, n_restarts=2)
    assert res.success
    assert jnp.allclose(res.x, jnp.zeros(2), atol=1e-3)

def test_run_optimization_diagnostics(capsys):
    mock_res = MagicMock()
    mock_res.success = True
    mock_res.x = jnp.array([0.0])
    mock_res.message = "Success"
    
    def mock_obj(x):
        return [0.0]
    
    initial_guess = jnp.array([1.0])
    
    run_optimization_diagnostics(mock_res, mock_obj, initial_guess)
    
    captured = capsys.readouterr()
    assert "Optimization converged successfully" in captured.out
    assert "Objective at initial guess" in captured.out

@patch('inscite_py.model.plot_fish.plt')
def test_plot_cappseq_vafs(mock_plt):
    cappseq_vafs = pl.DataFrame({
        "id_base": ["v1", "v2"],
        "P1": [0.1, 0.2],
        "P2": [0.3, 0.4]
    })
    pseudotime_points = jnp.array([1, 2])
    output_path = "dummy.png"
    
    plot_cappseq_vafs(cappseq_vafs, pseudotime_points, output_path)
    
    mock_plt.figure.assert_called()
    mock_plt.savefig.assert_called_with(output_path, dpi=150)

@patch('inscite_py.model.plot_fish.plt')
def test_plot_fish(mock_plt):
    times = jnp.array([0, 1])
    predicted_fractions = jnp.array([[0.5, 0.5], [0.5, 0.5]])
    n_clones = 2
    title = "Test"
    path = "fish.png"
    
    plot_fish(path, times, predicted_fractions, n_clones, title)
    
    mock_plt.subplots.assert_called()
    mock_plt.savefig.assert_called_with(path, dpi=300)

@patch('inscite_py.model.plot_fish.plt')
def test_plot_fitness_values(mock_plt):
    mean_fitness = jnp.array([1.0, 1.1])
    times = jnp.array([0, 1])
    path = "fitness.png"
    last = 1.0
    
    plot_fitness_values(mean_fitness, path, times, last)
    
    mock_plt.subplots.assert_called()
    mock_plt.savefig.assert_called_with(path, dpi=300)

@patch('inscite_py.model.plot_fish.plot_fish')
@patch('inscite_py.model.plot_fish.plot_fitness_values')
def test_generate_fish_plot(mock_plot_fitness, mock_plot_fish):
    # Test Mode 1
    use_fitness = True
    params = jnp.array([1.0, 0.5, 0.5])
    pseudotime = jnp.array([0, 1])
    n_clones = 2
    fixed_ic = None
    
    generate_fish_plot("path.png", use_fitness, params, pseudotime, n_clones, fixed_ic)
    
    mock_plot_fish.assert_called()
    mock_plot_fitness.assert_called()
    
    # Test Mode 2
    use_fitness = False
    params = jnp.array([0.5, 0.5, 0.5, 0.5])
    
    generate_fish_plot("path.png", use_fitness, params, pseudotime, n_clones, fixed_ic)
    mock_plot_fish.assert_called()

@patch('inscite_py.model.plot_fish.plt')
def test_plot_deviations(mock_plt):
    mock_res = MagicMock()
    mock_res.x = jnp.array([0.5, 0.5, 0.5, 0.5])
    
    pseudotime = jnp.array([1, 2])
    n_clones = 2
    alt = pl.DataFrame({"variant": ["v1"], "c1": [1], "c2": [0]})
    count = pl.DataFrame({"variant": ["v1"], "c1": [10], "c2": [10]})
    capp_vafs = jnp.array([[0.1, 0.1]])
    
    plot_deviations_from_observed_vafs("dev.png", False, mock_res, pseudotime, n_clones, alt, count, capp_vafs)
    
    mock_plt.savefig.assert_called()

def test_preprocessing(tmp_path):
    # Create dummy directory structure
    cappseq_dir = tmp_path / "cappseq"
    cappseq_dir.mkdir()
    
    # Create dummy CAPP-Seq files
    # P1: var1 (AF=0.1), var2 (AF=0.2)
    p1 = cappseq_dir / "LYM004-P1.txt"
    p1.write_text(
        "id_base\tref\talt\tAF\tdepth\tSupporting_reads\n"
        "chr1:100,A\tC\tT\t10%\t100\t10\n"
        "chr1:200,G\tA\tG\t20%\t100\t20\n"
    )
    
    # P2: var2 (AF=0.3), var3 (AF=0.4)
    p2 = cappseq_dir / "LYM004-P2.txt"
    p2.write_text(
        "id_base\tref\talt\tAF\tdepth\tSupporting_reads\n"
        "chr1:200,G\tA\tG\t30%\t100\t30\n"
        "chr1:300,T\tC\tA\t40%\t100\t40\n"
    )
    
    # Create dummy scDNA files
    scdna_dir = tmp_path / "scdna"
    scdna_dir.mkdir()
    
    # 1. alt_file: cell_id, var1, var2, var3
    # cell1: clone1, cell2: clone2
    alt_file = scdna_dir / "alt.csv"
    alt_file.write_text(
        "cell_id,chr1:100:C/T,chr1:200:A/G,chr1:300:C/A\n"
        "cell1,1,0,0\n"
        "cell2,0,1,1\n"
    )
    
    # 2. dp_file
    dp_file = scdna_dir / "dp.csv"
    dp_file.write_text(
        "cell_id,chr1:100:C/T,chr1:200:A/G,chr1:300:C/A\n"
        "cell1,10,10,10\n"
        "cell2,10,10,10\n"
    )
    
    # 3. cell_assignments_file
    cell_assignments_file = scdna_dir / "cell_assignments.tsv"
    cell_assignments_file.write_text(
        "cell\tnode\n"
        "cell1\t1\n"
        "cell2\t2\n"
    )
    
    # 4. copy_numbers_file
    # Amplicon, Clone_1, Clone_2
    copy_numbers_file = scdna_dir / "copy_numbers.tsv"
    copy_numbers_file.write_text(
        "Amplicon\tClone_1\tClone_2\n"
        "Amp1\t1\t1\n"
        "Amp2\t1\t1\n"
        "Amp3\t1\t1\n"
    )
    
    # 5. region_name_file
    # REGION, NAME
    # Map vars to amplicons
    region_name_file = scdna_dir / "region_names.csv"
    region_name_file.write_text(
        "REGION,NAME\n"
        "Amp1,chr1.100.C_T\n"
        "Amp2,chr1.200.A_G\n"
        "Amp3,chr1.300.C_A\n"
    )
    
    # Call preprocessing
    (
        cappseq_depths, 
        cappseq_supporting_reads, 
        cappseq_vafs, 
        pseudotime_points, 
        n_clones, 
        all_variants, 
        alt_allele_matrix, 
        allele_count_matrix
    ) = preprocessing(
        str(cappseq_dir),
        str(alt_file),
        str(dp_file),
        str(cell_assignments_file),
        str(copy_numbers_file),
        str(region_name_file)
    )
    
    # Assertions
    
    # Check pseudotime points: P1->0, P2->1
    assert jnp.allclose(pseudotime_points, jnp.array([0, 1]))
    
    # Check variants found in CAPP-Seq
    # var1 (chr1:100:C/T), var2 (chr1:200:A/G), var3 (chr1:300:C/A)
    # Note: load_data transforms chr1:100,A -> chr1:100:C/T
    # Our dummy files use chr1:100,A format for CAPP-Seq
    # But wait, our dummy CAPP-Seq files above used chr1:100,A format
    # Let's verify what preprocessing expects.
    # load_data transforms: chr1:100,A -> chr1:100:C/T
    # get_A_matrix transforms region names: chr1.100.C_T -> chr1:100:C/T
    # So they should match.
    
    expected_variants = {"chr1:100:C/T", "chr1:200:A/G", "chr1:300:C/A"}
    assert set(all_variants) == expected_variants
    
    # Check n_clones
    # We have Clone_1 and Clone_2 in copy_numbers, so 2 clones?
    # get_allele_matrices looks for columns starting with Clone_ and ending with _VAF/Copies
    # compute_mean_vaf_by_clone creates Clone_i_VAF from node i.
    # We have nodes 1 and 2. So we should get Clone_1_VAF and Clone_2_VAF.
    # So n_clones should be 2.
    assert n_clones == 2
    
    # Check matrices shapes
    # 3 variants
    assert alt_allele_matrix.shape[0] == 3
    assert allele_count_matrix.shape[0] == 3
    
    # Check CAPP-Seq data shapes
    # 3 variants, 2 timepoints
    assert cappseq_depths.shape == (3, 2)
    assert cappseq_supporting_reads.shape == (3, 2)
    assert cappseq_vafs.shape == (3, 2)


@patch('inscite_py.model.plot_fish.setup_ctDNA_model')
@patch('inscite_py.model.plot_fish.optimize_parameters')
@patch('inscite_py.model.plot_fish.run_optimization_diagnostics')
@patch('inscite_py.model.plot_fish.generate_fish_plot')
@patch('inscite_py.model.plot_fish.plot_deviations_from_observed_vafs')
def test_run_model(mock_plot_dev, mock_gen_fish, mock_diag, mock_opt, mock_setup):
    mock_setup.return_value = (None, None, None, None, None, None)
    mock_res = MagicMock()
    mock_res.x = jnp.array([])
    mock_opt.return_value = mock_res
    
    capp_supp = jnp.array([])
    capp_depth = jnp.array([])
    alt = pl.DataFrame({"variant": ["v1"], "c1": [1]})
    count = pl.DataFrame({"variant": ["v1"], "c1": [1]})
    pseudo = jnp.array([1])
    capp_vafs = jnp.array([])
    
    run_model(True, capp_supp, capp_depth, alt, count, pseudo, capp_vafs, None, "fish.png", "dev.png", 42)
    
    mock_setup.assert_called()
    mock_opt.assert_called()
    mock_diag.assert_called()
    mock_gen_fish.assert_called()
    mock_plot_dev.assert_called()
