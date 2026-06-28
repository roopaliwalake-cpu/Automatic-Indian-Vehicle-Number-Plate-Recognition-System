CREATE DATABASE IF NOT EXISTS numberplate_db;
USE numberplate_db;

CREATE TABLE IF NOT EXISTS users (
    user_id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    email VARCHAR(150) NOT NULL UNIQUE,
    password VARCHAR(255) NOT NULL
);

CREATE TABLE IF NOT EXISTS owners (
    owner_id INT AUTO_INCREMENT PRIMARY KEY,
    owner_name VARCHAR(100) NOT NULL,
    phone VARCHAR(20),
    email VARCHAR(150),
    address TEXT
);

CREATE TABLE IF NOT EXISTS vehicles (
    vehicle_number VARCHAR(20) PRIMARY KEY,
    brand VARCHAR(100),
    colour VARCHAR(50),
    vehicle_type VARCHAR(50),
    owner_id INT,
    FOREIGN KEY (owner_id) REFERENCES owners(owner_id)
);

CREATE TABLE IF NOT EXISTS detections (
    detection_id INT AUTO_INCREMENT PRIMARY KEY,
    vehicle_number VARCHAR(20) NOT NULL,
    image_path VARCHAR(255),
    detected_time DATETIME NOT NULL
);

INSERT IGNORE INTO owners (owner_id, owner_name, phone, email, address) VALUES
(1, 'Ravi Kumar', '9876543210', 'ravi@example.com', 'Bengaluru, Karnataka'),
(2, 'Anita Sharma', '9876501234', 'anita@example.com', 'Mumbai, Maharashtra'),
(3, 'Kiran Rao', '9988776655', 'kiran@example.com', 'Delhi');

INSERT IGNORE INTO vehicles (vehicle_number, brand, colour, vehicle_type, owner_id) VALUES
('KA01AB1234', 'Maruti Suzuki', 'White', 'Car', 1),
('KA05MJ431', 'Honda', 'Black', 'Bike', 1),
('MH12DE1433', 'Hyundai', 'Silver', 'Car', 2),
('DL8CAF5032', 'Toyota', 'Blue', 'Car', 3),
('22BH1234AA', 'Tata', 'White', 'Car', 2);
