pub fn sigmoid(matrix: &mut Vec<Vec<f32>>) {
    for row_idx in 0..matrix.len() {
	for col_idx in 0..matrix[row_idx].len() {
	    matrix[row_idx][col_idx] = 1.0 / (1.0 + (-1.0 * matrix[row_idx][col_idx]).exp());
	}
    }
}
