package com.example;

import org.apache.spark.api.java.*;
import org.apache.spark.SparkConf;

import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.RowFactory;
import org.apache.spark.sql.types.StructType;
import org.apache.spark.sql.types.StructField;
import org.apache.spark.sql.types.DataTypes;

import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.ml.clustering.KMeans;
import org.apache.spark.ml.clustering.KMeansModel;

import scala.Tuple2;

import java.util.*;
import java.io.Serializable;
import java.io.FileWriter;
import java.io.PrintWriter;

public class ManualKMeans implements Serializable {

    // Parse a line into a double[]
    public static double[] parseVector(String line) {
        String[] parts = line.trim().split(",");
        List<Double> values = new ArrayList<>();
        for (String p : parts) {
            try {
                values.add(Double.parseDouble(p));
            } catch (NumberFormatException e) {
                // ignore non-numeric tokens (like labels in Iris dataset)
            }
        }
        double[] vec = new double[values.size()];
        for (int i = 0; i < values.size(); i++) {
            vec[i] = values.get(i);
        }
        return vec;
    }

    // Euclidean distance
    public static double distance(double[] v1, double[] v2) {
        double sum = 0.0;
        for (int i = 0; i < v1.length; i++) {
            double d = v1[i] - v2[i];
            sum += d * d;
        }
        return Math.sqrt(sum);
    }

    // Add two vectors
    public static double[] add(double[] v1, double[] v2) {
        double[] res = new double[v1.length];
        for (int i = 0; i < v1.length; i++) {
            res[i] = v1[i] + v2[i];
        }
        return res;
    }

    // Divide vector by scalar
    public static double[] div(double[] v, int n) {
        double[] res = new double[v.length];
        for (int i = 0; i < v.length; i++) {
            res[i] = v[i] / n;
        }
        return res;
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 3) {
            System.err.println("Usage: ManualKMeans <inputPath> <centersPath> <maxIterations>");
            System.exit(1);
        }

        String inputPath = args[0];
        String centersPath = args[1];
        int maxIterations = Integer.parseInt(args[2]);

        SparkConf conf = new SparkConf().setAppName("ManualKMeans");
        JavaSparkContext sc = new JavaSparkContext(conf);

        // Load points (strings -> vectors)
        JavaRDD<String> rawLines = sc.textFile(inputPath);
        JavaRDD<double[]> points = rawLines
            .map(ManualKMeans::parseVector)
            .filter(vec -> vec.length > 0)
            .cache();

        // Extract true labels for accuracy (last token in CSV row)
        JavaRDD<String> trueLabels = rawLines
            .map(line -> {
                String[] toks = line.trim().split(",");
                return toks[toks.length - 1];
            });

        // Load initial centers (one vector per line)
        List<double[]> centers = new ArrayList<>(
            sc.textFile(centersPath)
              .map(ManualKMeans::parseVector)
              .filter(vec -> vec.length > 0)
              .collect()
        );

        // ---------------------------
        // Manual parallel KMeans (RDD-based)
        // ---------------------------
        long startTime = System.currentTimeMillis();

        for (int iter = 0; iter < maxIterations; iter++) {
            final List<double[]> currentCenters = centers;

            // Assign each point to nearest center
            JavaPairRDD<Integer, Tuple2<double[], Integer>> clusterAssignments = points.mapToPair(point -> {
                double minDist = Double.MAX_VALUE;
                int bestCenter = 0;
                for (int i = 0; i < currentCenters.size(); i++) {
                    double dist = distance(point, currentCenters.get(i));
                    if (dist < minDist) {
                        minDist = dist;
                        bestCenter = i;
                    }
                }
                return new Tuple2<>(bestCenter, new Tuple2<>(point, 1));
            });

            // Sum points and counts per cluster
            Map<Integer, Tuple2<double[], Integer>> clusterSums = clusterAssignments
                    .reduceByKey((a, b) -> new Tuple2<>(add(a._1, b._1), a._2 + b._2))
                    .collectAsMap();

            // Update centers
            for (Map.Entry<Integer, Tuple2<double[], Integer>> entry : clusterSums.entrySet()) {
                int clusterId = entry.getKey();
                double[] sum = entry.getValue()._1;
                int count = entry.getValue()._2;
                centers.set(clusterId, div(sum, count));
            }

            // Print centers with 4 decimals (keeps your original output)
            System.out.println("Iteration " + (iter + 1) + " centers:");
            for (int i = 0; i < centers.size(); i++) {
                System.out.print("Center " + i + ": [");
                for (int j = 0; j < centers.get(i).length; j++) {
                    System.out.printf("%.4f", centers.get(i)[j]);
                    if (j < centers.get(i).length - 1) System.out.print(", ");
                }
                System.out.println("]");
            }
        }

        long endTime = System.currentTimeMillis();
        double manualRuntime = (endTime - startTime) / 1000.0;

        // Save final centers locally (formatted)
        try (PrintWriter writer = new PrintWriter(new FileWriter("final_centers.txt"))) {
            for (int i = 0; i < centers.size(); i++) {
                writer.print("Center " + i + ": [");
                for (int j = 0; j < centers.get(i).length; j++) {
                    writer.printf("%.4f", centers.get(i)[j]);
                    if (j < centers.get(i).length - 1) writer.print(", ");
                }
                writer.println("]");
            }
        }

        // ---------------------------
        // Manual accuracy (majority vote mapping)
        // ---------------------------
        List<String> labelsList = trueLabels.collect();
        List<double[]> pointList = points.collect();

        // Map each cluster id -> majority true label
        Map<Integer, String> clusterToLabel = new HashMap<>();
        for (int c = 0; c < centers.size(); c++) {
            Map<String, Integer> freq = new HashMap<>();
            for (int i = 0; i < pointList.size(); i++) {
                // find nearest center for this point
                double minDist = Double.MAX_VALUE;
                int bestCluster = 0;
                for (int k = 0; k < centers.size(); k++) {
                    double dist = distance(pointList.get(i), centers.get(k));
                    if (dist < minDist) {
                        minDist = dist;
                        bestCluster = k;
                    }
                }
                if (bestCluster == c) {
                    String lab = labelsList.get(i);
                    freq.put(lab, freq.getOrDefault(lab, 0) + 1);
                }
            }
            String majority = freq.entrySet().stream()
                                  .max(Map.Entry.comparingByValue())
                                  .map(Map.Entry::getKey)
                                  .orElse("Unknown");
            clusterToLabel.put(c, majority);
        }

        // Count correct predictions
        int correct = 0;
        for (int i = 0; i < pointList.size(); i++) {
            double minDist = Double.MAX_VALUE;
            int bestCluster = 0;
            for (int k = 0; k < centers.size(); k++) {
                double dist = distance(pointList.get(i), centers.get(k));
                if (dist < minDist) {
                    minDist = dist;
                    bestCluster = k;
                }
            }
            String predictedLabel = clusterToLabel.get(bestCluster);
            if (predictedLabel.equals(labelsList.get(i))) correct++;
        }
        double manualAccuracy = 100.0 * correct / pointList.size();

        System.out.printf("Manual KMeans runtime: %.4f seconds\n", manualRuntime);
        System.out.printf("Manual KMeans clustering accuracy: %.2f%%\n", manualAccuracy);

        // ---------------------------
        // Built-in MLlib KMeans (DataFrame API) - for comparison
        // ---------------------------

        // Create a SparkSession from the existing SparkContext
        SparkSession spark = SparkSession.builder().sparkContext(sc.sc()).getOrCreate();

        // Build DataFrame rows from pointList
        List<Row> rowData = new ArrayList<>();
        for (double[] arr : pointList) {
            Object[] objs = new Object[arr.length];
            for (int i = 0; i < arr.length; i++) objs[i] = arr[i];
            rowData.add(RowFactory.create(objs));
        }

        // Build schema f0,f1,...fn
        int dim = pointList.get(0).length;
        StructField[] fields = new StructField[dim];
        String[] featureCols = new String[dim];
        for (int i = 0; i < dim; i++) {
            featureCols[i] = "f" + i;
            fields[i] = DataTypes.createStructField(featureCols[i], DataTypes.DoubleType, false);
        }
        StructType schema = DataTypes.createStructType(fields);

        Dataset<Row> df = spark.createDataFrame(rowData, schema);

        // Assemble features vector
        VectorAssembler assembler = new VectorAssembler()
                .setInputCols(featureCols)
                .setOutputCol("features");
        Dataset<Row> featureDf = assembler.transform(df).select("features");

        // Run MLlib KMeans
        long startMLlib = System.currentTimeMillis();
        KMeans kmeans = new KMeans().setK(centers.size()).setSeed(42L).setFeaturesCol("features").setPredictionCol("prediction");
        KMeansModel model = kmeans.fit(featureDf);
        Dataset<Row> predictions = model.transform(featureDf).select("prediction");
        List<Row> predRows = predictions.collectAsList();
        long endMLlib = System.currentTimeMillis();
        double mllibRuntime = (endMLlib - startMLlib) / 1000.0;

        // Convert predictions to int list
        List<Integer> predList = new ArrayList<>(predRows.size());
        for (Row r : predRows) {
            // prediction is numeric (int)
            Object o = r.get(0);
            int val = (o instanceof Integer) ? (Integer) o : ((Number) o).intValue();
            predList.add(val);
        }

        // MLlib accuracy: majority-vote mapping cluster -> most frequent label
        Map<Integer, String> mllibClusterToLabel = new HashMap<>();
        for (int c = 0; c < centers.size(); c++) {
            Map<String, Integer> freq = new HashMap<>();
            for (int i = 0; i < predList.size(); i++) {
                if (predList.get(i) == c) {
                    String lab = labelsList.get(i);
                    freq.put(lab, freq.getOrDefault(lab, 0) + 1);
                }
            }
            String majority = freq.entrySet().stream()
                                  .max(Map.Entry.comparingByValue())
                                  .map(Map.Entry::getKey)
                                  .orElse("Unknown");
            mllibClusterToLabel.put(c, majority);
        }

        int mllibCorrect = 0;
        for (int i = 0; i < predList.size(); i++) {
            String predictedLabel = mllibClusterToLabel.get(predList.get(i));
            if (predictedLabel.equals(labelsList.get(i))) mllibCorrect++;
        }
        double mllibAccuracy = 100.0 * mllibCorrect / predList.size();

        System.out.printf("MLlib KMeans runtime: %.4f seconds\n", mllibRuntime);
        System.out.printf("MLlib KMeans clustering accuracy: %.2f%%\n", mllibAccuracy);

        // Stop Spark session/context
        spark.stop();
        sc.close();
    }
}



