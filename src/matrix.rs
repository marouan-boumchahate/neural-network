use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::operations::add;
use crate::operations::mul;
use crate::operations::relu;
use crate::operations::sigmoid;
use crate::operations::sme;
use crate::operations::sme_derivative;
use crate::operations::transpose;
use crate::operations::sigmoid_derivative;
use crate::operations::relu_derivative;
use crate::operations::elementwise_mul;
use crate::operations::cartesian_product;
use crate::operations::scale;

#[derive(PartialEq, Debug, Clone)]
pub enum Type { INPUT, WEIGHT, BIAS, HIDDEN_LAYER, OUTPUT }
#[derive(PartialEq, Debug, Clone)]
pub enum Function { SIGMOID, RELU, NONE }

const SEED_VALUE: u64 = 68;

#[derive(Clone)]
pub struct Matrix {
    pub r#type: Type,
    column: usize,
    row: usize,
    data: Vec<f32>,
    activation: Function,
}

impl Matrix {
    pub fn get_row(&self) -> usize { self.row }

    fn gen_vector(total_size: usize) -> Vec<f32> {
	let mut rng = StdRng::seed_from_u64(SEED_VALUE);
	let mut vector: Vec<f32> = Vec::new();

	for idx in 0..total_size {
	    vector.push(rng.random_range(-10.0..=10.0));
	}

	vector
    }

    pub fn new(r#type: Type, activation: Function, column: usize, row: usize) -> Self {
	Self {
	    r#type,
	    activation,
	    data: Self::gen_vector(column * row),
	    column,
	    row
	}
    }

    pub fn set_data(&mut self, new_data: Vec<f32>) { self.data = new_data; }

    pub fn calculate_layer(&mut self, input_layer: &Self, weights: &Self, biases: &Self) {
	if self.r#type != Type::HIDDEN_LAYER && self.r#type != Type::OUTPUT {
	    println!("ERROR (src/matrix.rs - calculate_layer()): Self object expected to be of type Hidden or Output!");
	    return;
	}

	if (input_layer.r#type != Type::HIDDEN_LAYER && input_layer.r#type != Type::INPUT) || weights.r#type != Type::WEIGHT || biases.r#type != Type::BIAS {
	    println!("ERROR (src/matrix.rs - calculate_layer()): Incorrect parameters; expected (input/hidden, weights, biases)");
	    return;
	}

	mul(&mut self.data, &weights.data, &input_layer.data, weights.row, input_layer.column);
	add(&mut self.data, &biases.data);
	match self.activation {
	    Function::SIGMOID => sigmoid(&mut self.data),
	    Function::RELU => relu(&mut self.data),
	    _ => println!("ERROR (src/matrix.rs - calculate_layer()): Incorrect activation function.")
	}
    }

    pub fn compute_loss(&self, actual_output: &Vec<f32>) -> Vec<f32> { sme(&actual_output, &self.data) }

    pub fn compute_loss_gradient(&self, actual_output: &Vec<f32>) -> Vec<f32> { sme_derivative(&actual_output, &self.data) }

    pub fn compute_bias_gradients(&mut self, current_layer_gradients: &Self) {
	self.data = current_layer_gradients.data.clone();
    }

    pub fn compute_weight_gradients(&mut self, forward_layer_values: &Self, prev_layer_gradients: &Self) {
	cartesian_product(
		&mut self.data, 
		&prev_layer_gradients.data, 
		&forward_layer_values.data
	);
    }

    pub fn compute_layer_gradients(&mut self, forward_weights: &mut Self, prev_layer_gradients: &Self) {
	// Compute the weights transpose	
	forward_weights.data = transpose(&forward_weights.data, forward_weights.column, forward_weights.row);
	
	// Swap row and column sizes
	let temp = forward_weights.column;
	forward_weights.column = forward_weights.row;
	forward_weights.row = temp;

	// Compute the derivatives of the current layer
	match self.activation {
	    Function::SIGMOID => sigmoid_derivative(&mut self.data),
	    Function::RELU => relu_derivative(&mut self.data),
	    _ => println!("ERROR (src/matrix.rs - compute_layer_gradients()): Incorrect activation function.")
	}

	// Multiply TWeights with the previous gradients
	let mut sub_result: Vec<f32> = vec![0.0; forward_weights.row];
	mul(&mut sub_result, &forward_weights.data, &prev_layer_gradients.data, forward_weights.row, prev_layer_gradients.column);

	// Element wise multiplication between sub_result and the self new data vector
	let mut result: Vec<f32> = vec![0.0; sub_result.len()];
	elementwise_mul(&mut result, &sub_result, &self.data);

	self.data = result;
    }

    pub fn optimize_weights(&mut self, old_weights: &Self, learning_rate: &f32) {
	let n: f32 = -1.0 * learning_rate; // formula is 'W_new = W_old - n * gradients' 

	scale(&mut self.data, &n);
	add(&mut self.data, &old_weights.data);
    }

    pub fn display(&self) {
	println!("Type is {:?}", self.r#type);
	println!("Col size is {}", self.column);
	println!("Row size is {}", self.row);
	println!("Data is {:?}", self.data);
	println!("Activation function is {:?}", self.activation);
    }

    pub fn line(&self) {
	println!("[{:?}] {}x{} {:?}", self.r#type, self.row, self.column, self.activation);
    }
}
