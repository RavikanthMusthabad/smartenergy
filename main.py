from smartenergy.pipeline.training_pipeline import Training_Pipeline


if __name__ == "__main__":
    training_pipeline = Training_Pipeline()
    model_trainer_artifact = training_pipeline.run_pipeline()