package proj;

import java.io.IOException;
import java.util.*;
import org.apache.hadoop.io.*;
import org.apache.hadoop.mapreduce.Reducer;

public class Reduce extends Reducer<IntWritable, Text, NullWritable, Text> {

    @Override
    public void reduce(IntWritable key, Iterable<Text> values, Context context)
            throws IOException, InterruptedException {

        List<double[]> points = new ArrayList<>();
        int dimensions = 0;

        for (Text val : values) {
            String[] parts = val.toString().split(",");
            dimensions = parts.length - 1; // ignore label
            double[] point = new double[dimensions];
            for (int i = 0; i < dimensions; i++) {
                point[i] = Double.parseDouble(parts[i]);
            }
            points.add(point);
        }

        double[] newCenter = new double[dimensions];
        for (double[] point : points) {
            for (int i = 0; i < dimensions; i++) {
                newCenter[i] += point[i];
            }
        }
        for (int i = 0; i < dimensions; i++) {
            newCenter[i] /= points.size();
        }

        // Format output to 1 decimal digit
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < newCenter.length; i++) {
            sb.append(String.format("%.1f", newCenter[i]));
            if (i < newCenter.length - 1) sb.append(",");
        }

        context.write(NullWritable.get(), new Text(sb.toString()));
    }
}