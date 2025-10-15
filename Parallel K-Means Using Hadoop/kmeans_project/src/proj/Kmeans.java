package proj;

import java.io.*;
import java.util.*;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.*;
import org.apache.hadoop.io.*;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;

public class Kmeans {

    public static void main(String[] args) throws Exception {
        String inputPath = args[0];        // Data file
        String centerPath = args[1];       // Initial centers file path
        String outputBasePath = args[2];   // Base output directory

        int maxIterations = 5;

        for (int i = 0; i < maxIterations; i++) {
            Configuration conf = new Configuration();
            conf.set("centers.path", centerPath); // Pass center path to mapper

            Job job = Job.getInstance(conf, "KMeans Iteration " + i);
            job.setJarByClass(Kmeans.class);
            job.setMapperClass(KMeansMapper.class);
            job.setReducerClass(Reduce.class);

            job.setMapOutputKeyClass(IntWritable.class);
            job.setMapOutputValueClass(Text.class);
            job.setOutputKeyClass(NullWritable.class);
            job.setOutputValueClass(Text.class);

            FileInputFormat.addInputPath(job, new Path(inputPath));
            Path outputPath = new Path(outputBasePath + "/iter" + i);

            // Delete output directory if it already exists
            FileSystem fs = FileSystem.get(conf);
            if (fs.exists(outputPath)) {
                fs.delete(outputPath, true);
            }

            FileOutputFormat.setOutputPath(job, outputPath);

            boolean success = job.waitForCompletion(true);
            if (!success) {
                System.err.println("Iteration " + i + " failed.");
                return;
            }

            // Read new centers from output and write them back to centerPath
            List<double[]> centers = readCentersFromOutput(outputPath, conf);
            writeCentersToFile(centers, centerPath, conf);
            System.out.println("Completed iteration: " + (i + 1));
        }
    }

    // Read centers from part-r-* file
    public static List<double[]> readCentersFromOutput(Path outputPath, Configuration conf) throws IOException {
        List<double[]> centers = new ArrayList<>();
        FileSystem fs = FileSystem.get(conf);
        FileStatus[] files = fs.listStatus(outputPath);

        for (FileStatus status : files) {
            if (status.getPath().getName().startsWith("part-r")) {
                FSDataInputStream in = fs.open(status.getPath());
                BufferedReader br = new BufferedReader(new InputStreamReader(in));
                String line;
                while ((line = br.readLine()) != null) {
                    String[] parts = line.trim().split(",");
                    double[] center = new double[parts.length];
                    for (int i = 0; i < parts.length; i++) {
                        center[i] = Double.parseDouble(parts[i]);
                    }
                    centers.add(center);
                }
                br.close();
            }
        }
        return centers;
    }

    // Write centers back to center.txt with 1 decimal precision
    public static void writeCentersToFile(List<double[]> centers, String centerPath, Configuration conf) throws IOException {
        Path path = new Path(centerPath);
        FileSystem fs = FileSystem.get(conf);

        // Overwrite file
        FSDataOutputStream out = fs.create(path, true);

        for (double[] center : centers) {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < center.length; i++) {
                sb.append(String.format("%.1f", center[i]));  // 1 float digit
                if (i < center.length - 1) sb.append(",");
            }
            sb.append("\n");
            out.writeBytes(sb.toString());
        }

        out.close();
    }
}