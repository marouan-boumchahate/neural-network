use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

#[derive(PartialEq, Debug, Clone)]
pub enum Type { INPUT, WEIGHT, HIDDEN_LAYER, OUTPUT }
#[derive(PartialEq, Debug, Clone)]
pub enum Function { SIGMOID, RELU, NONE }

pub struct Matrix {
    r#type: Type,
    column: usize,
    row: usize,
    data: Vec<f32>,
    activation: Function,
}

impl Matrix {
    pub fn get_row(&self) -> usize { self.row }

    pub fn new(r#type: Type, activation: Function, column: usize, row: usize) -> Self {
	Self {
	    r#type,
	    activation,
	    data: vec![0.0; row * column],
	    column,
	    row
	}
    }

    pub fn set_data(&mut self, new_data: Vec<f32>) {
	self.data = new_data;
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
