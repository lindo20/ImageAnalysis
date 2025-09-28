import React, { useState, useEffect, useRef } from 'react';
import * as tf from '@tensorflow/tfjs';
import { Container, Row, Col, Button, Card, Spinner, Alert } from 'react-bootstrap';
import 'bootstrap/dist/css/bootstrap.min.css';
import './App.css';
import { createDentalModel, classifyDentalImage, DENTAL_CATEGORIES } from './DentalModel';

function App() {
  const [isModelLoading, setIsModelLoading] = useState(false);
  const [model, setModel] = useState<tf.LayersModel | null>(null);
  const [imageURL, setImageURL] = useState<string | null>(null);
  const [results, setResults] = useState<Array<{ className: string; probability: number }>>([]);
  const [error, setError] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);

  const imageRef = useRef<HTMLImageElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Load the model on component mount
  useEffect(() => {
    loadModel();
  }, []);

  const loadModel = async () => {
    setIsModelLoading(true);
    try {
      // Load our custom dental radiography model
      const dentalModel = await createDentalModel();
      setModel(dentalModel);
      setIsModelLoading(false);
      console.log("Dental radiography model loaded successfully");
    } catch (error) {
      console.error("Model loading error:", error);
      setError('Failed to load the dental radiography model. Please try again later.');
      setIsModelLoading(false);
    }
  };

  const uploadImage = (e: React.ChangeEvent<HTMLInputElement>) => {
    const { files } = e.target;
    if (files && files.length > 0) {
      setImageURL(URL.createObjectURL(files[0]));
      setResults([]);
    }
  };

  // Wait for image to load before analyzing
  useEffect(() => {
    if (imageRef.current && imageURL) {
      // Make sure image is fully loaded
      if (!imageRef.current.complete) {
        imageRef.current.onload = () => {
          console.log("Image loaded successfully");
        };
      }
    }
  }, [imageURL]);

  const identify = async () => {
    if (!model || !imageRef.current || !imageURL) {
      console.log("Missing required data:", { model: !!model, imageRef: !!imageRef.current, imageURL });
      setError("Missing required data for analysis. Please try uploading the image again.");
      return;
    }
    
    setIsAnalyzing(true);
    try {
      // Ensure image is loaded and visible in DOM
      if (!imageRef.current.complete) {
        await new Promise((resolve) => {
          imageRef.current!.onload = resolve;
        });
      }
      
      // Use our custom dental model to classify the image
      const predictions = await classifyDentalImage(model, imageRef.current);
      console.log("Dental analysis results:", predictions);
      setResults(predictions);
      setError(null);
    } catch (error) {
      console.error("Analysis error:", error);
      setError('Error analyzing the dental image. Please try again.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const triggerUpload = () => {
    if (fileInputRef.current) {
      fileInputRef.current.click();
    }
  };

  return (
    <Container className="mt-5">
      <Row className="mb-4">
        <Col>
          <h1 className="text-center">CNN Image Analyzer</h1>
          <p className="text-center text-muted">
            Upload an image to analyze it using a pre-trained Convolutional Neural Network
          </p>
        </Col>
      </Row>

      {error && (
        <Row className="mb-3">
          <Col>
            <Alert variant="danger">{error}</Alert>
          </Col>
        </Row>
      )}

      <Row className="mb-3">
        <Col className="d-flex justify-content-center">
          <Card style={{ width: '100%', maxWidth: '500px' }}>
            <Card.Body>
              <div className="text-center mb-3">
                {isModelLoading ? (
                  <div className="d-flex flex-column align-items-center">
                    <Spinner animation="border" role="status" />
                    <span className="mt-2">Loading model...</span>
                  </div>
                ) : (
                  <>
                    <input
                      type="file"
                      accept="image/*"
                      onChange={uploadImage}
                      ref={fileInputRef}
                      style={{ display: 'none' }}
                    />
                    <Button 
                      variant="primary" 
                      onClick={triggerUpload}
                      disabled={isModelLoading}
                      className="mb-3"
                    >
                      Upload Image
                    </Button>
                    
                    {imageURL && (
                      <div className="mt-3 mb-3">
                        <div style={{ maxHeight: '300px', overflow: 'hidden' }}>
                          <img
                            src={imageURL}
                            alt="Upload"
                            ref={imageRef}
                            crossOrigin="anonymous"
                            style={{ maxWidth: '100%', maxHeight: '300px' }}
                          />
                        </div>
                        <Button
                          variant="success"
                          className="mt-3"
                          onClick={identify}
                          disabled={isAnalyzing || !model}
                        >
                          {isAnalyzing ? (
                            <>
                              <Spinner
                                as="span"
                                animation="border"
                                size="sm"
                                role="status"
                                aria-hidden="true"
                                className="me-2"
                              />
                              Analyzing...
                            </>
                          ) : (
                            'Analyze Image'
                          )}
                        </Button>
                      </div>
                    )}
                  </>
                )}
              </div>
            </Card.Body>
          </Card>
        </Col>
      </Row>

      {results.length > 0 && (
        <Row>
          <Col>
            <Card>
              <Card.Header>Analysis Results</Card.Header>
              <Card.Body>
                <table className="table">
                  <thead>
                    <tr>
                      <th>Class</th>
                      <th>Confidence</th>
                    </tr>
                  </thead>
                  <tbody>
                    {results.map((result, index) => (
                      <tr key={index}>
                        <td>{result.className}</td>
                        <td>{(result.probability * 100).toFixed(2)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </Card.Body>
            </Card>
          </Col>
        </Row>
      )}
    </Container>
  );
}

export default App;
