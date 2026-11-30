use rand::RngExt;

pub fn random(rowl: usize, coll: usize) -> Vec<Vec<f32>> {
    let mut mat = vec![vec![0.0; coll]; rowl];
    let mut rng = rand::rng();

    for row_idx in 0..rowl {
	for col_idx in 0..coll {
	    mat[row_idx][col_idx] = rng.random_range(-10.0..10.0);
    	}
    }

    mat
}

pub fn is_mul_valid(left_mat: &Vec<Vec<f32>>, right_mat: &Vec<Vec<f32>>) -> bool {
    left_mat[0].len() == right_mat.len()
}

pub fn mul(left_mat: &Vec<Vec<f32>>, right_mat: &Vec<Vec<f32>>) -> Vec<Vec<f32>> {
    if !is_mul_valid(&left_mat, &right_mat) {
	println!("[MATRIX::MUL] Inconsistency => Left matrix column length ({}) is NOT equal to the right matrix row length ({})", left_mat[0].len(), right_mat.len());
	return vec![vec![]];
    }

    let mut result = vec![vec![0.0; right_mat[0].len()]; left_mat.len()];
    for row_idx in 0..result.len() {
	for col_idx in 0..result[row_idx].len() {
		for i in 0..left_mat[row_idx].len() {
			result[row_idx][col_idx] += left_mat[row_idx][i] * right_mat[i][col_idx];
		}
	}
    }

    result
}

pub fn to_column(row_vector: &Vec<f32>) -> Vec<Vec<f32>> {
    let mut mat = vec![vec![0.0; 1]; row_vector.len()];
//    println!("row length is {}", row_vector.len());
    for idx in 0..row_vector.len() {
	mat[idx][0] = row_vector[idx];
    }

    mat
}

pub fn display(mat: &Vec<Vec<f32>>, label: &str) {
    println!("{}:", label);
    for row in mat {
	for value in row {
	    print!("{}   ", value);
	}
	println!();
    }
    println!();
}
