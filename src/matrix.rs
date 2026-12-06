use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::operations::add;
use crate::operations::mul;
use crate::operations::relu;
use crate::operations::sigmoid;

#[derive(PartialEq, Debug, Clone)]
pub enum Type { INPUT, WEIGHT, BIAS, HIDDEN_LAYER, OUTPUT }
#[derive(PartialEq, Debug, Clone)]
pub enum Function { SIGMOID, RELU, NONE }

const SEED_VALUE: u64 = 68;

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
