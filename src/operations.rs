pub fn mul(result: &mut Vec<f32>, left: &Vec<f32>, right: &Vec<f32>, row: usize, col: usize) {
    for row_idx in 0..row {
	for col_idx in 0..col {
	    result[row_idx] += left[row_idx * col + col_idx] * right[col_idx];	    	    
	}
    }
}

pub fn add(result: &mut Vec<f32>, vector: &Vec<f32>) {
    for idx in 0..result.len() {
	result[idx] += vector[idx];
    }
}

pub fn sigmoid(result: &mut Vec<f32>) {
    for idx in 0..result.len() { result[idx] = 1.0 / (1.0 + (-1.0 * result[idx]).exp()); }
}

pub fn relu(result: &mut Vec<f32>) {
    for idx in 0..result.len() { 
	if result[idx] < 0.0 { result[idx] = 0.0; }
    }
}
