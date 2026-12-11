pub fn mul(result: &mut Vec<f32>, left: &Vec<f32>, right: &Vec<f32>, row: usize, col: usize) {
    for row_idx in 0..row {
	for col_idx in 0..col {
	    result[row_idx] += left[row_idx * col + col_idx] * right[col_idx];	    	    
	}
    }
}

pub fn elementwise_mul(result: &mut Vec<f32>, left: &Vec<f32>, right: &Vec<f32>) {
    if left.len() != right.len() {
	println!("ERROR (src/operations.rs - elementwise_mul()): Vectors' sizes must be equal.");
	return;
    }

    for idx in 0..left.len() {
	result[idx] = left[idx] * right[idx];	
    }
}

pub fn cartesian_product(result: &mut Vec<f32>, left: &Vec<f32>, right: &Vec<f32>) {
    for left_idx in 0..left.len() {
	for right_idx in 0..right.len() {
	    result[(left_idx * right.len()) + right_idx] = left[left_idx] * right[right_idx];
//	    println!("=> {} x {} = {}", left[left_idx], right[right_idx], result[(left_idx * right.len()) + right_idx])
	}
    }
//    println!("\n\n");
}

pub fn add(result: &mut Vec<f32>, vector: &Vec<f32>) {
    for idx in 0..result.len() {
	result[idx] += vector[idx];
    }
}

pub fn scale(result: &mut Vec<f32>, scalar: &f32) {
    for idx in 0..result.len() {
	result[idx] *= scalar;
    }
}

pub fn transpose(matrix: &Vec<f32>, target_row: usize, target_col: usize) -> Vec<f32> {
    let mut result: Vec<f32> = Vec::new();
    
    for idx_row in 0..target_row {
	for idx_col in 0..target_col {
	    result.push(matrix[idx_row + (idx_col * target_row)]);
	}
    }

    result
}

pub fn sigmoid(result: &mut Vec<f32>) {
    for idx in 0..result.len() { result[idx] = 1.0 / (1.0 + (-1.0 * result[idx]).exp()); }
}

pub fn sigmoid_derivative(result: &mut Vec<f32>) {
    for idx in 0..result.len() { result[idx] = result[idx] * (1.0 - result[idx]); }    
}

pub fn relu(result: &mut Vec<f32>) {
    for idx in 0..result.len() { 
	if result[idx] < 0.0 { 
	    result[idx] = 0.0; 
	}
    }
}

pub fn relu_derivative(result: &mut Vec<f32>) {
    for idx in 0..result.len() { 
	result[idx] = if result[idx] <= 0.0 { 0.0 } else { 1.0 };
    }
}

pub fn sme(actual: &Vec<f32>, predicted: &Vec<f32>) -> Vec<f32> {
    let mut result: Vec<f32> = Vec::new();

    for idx in 0..actual.len() {
	result.push(0.5 * (actual[idx] - predicted[idx]).powi(2));
    }

    result
}

pub fn sme_derivative(actual: &Vec<f32>, predicted: &Vec<f32>) -> Vec<f32> {
    let mut result: Vec<f32> = Vec::new();

    for idx in 0..actual.len() {
	result.push(actual[idx] - predicted[idx]);
    }

    result
}
