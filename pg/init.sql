CREATE EXTENSION IF NOT EXISTS "uuid-ossp"; 

CREATE TABLE IF NOT EXISTS evaluation_runs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    run_id UUID,
    avg_loss FLOAT,
    created_at TIMESTAMP NOT NULL DEFAULT NOW()

);
--
CREATE TABLE IF NOT EXISTS training_runs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    run_id UUID,
    loss FLOAT,
    epochs INT,
    created_at TIMESTAMP NOT NULL DEFAULT NOW()
);