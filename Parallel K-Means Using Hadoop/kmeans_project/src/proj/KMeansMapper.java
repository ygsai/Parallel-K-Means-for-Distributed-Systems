package proj;

import java.io.*;
import java.util.*;
import org.apache.hadoop.fs.*;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.io.*;
import org.apache.hadoop.mapreduce.Mapper;

public class KMeansMapper extends Mapper<LongWritable, Text, IntWritable, Text> {

    private List<double[]> centers = new ArrayList<>();

    @Override
    protected void setup(Context context) throws IOException {
        Configuration conf = context.getConfiguration();

        // Get the full HDFS path of center.txt from config
        String centersFilePath = conf.get("centers.path");
        Path centerPath = new Path(centersFilePath);

        FileSystem fs = FileSystem.get(conf);
        BufferedReader br = new BufferedReader(new InputStreamReader(fs.open(centerPath)));

        String line;
        while ((line = br.readLine()) != null) {
            String[] parts = line.split(",");
            double[] center = new double[parts.length];
            for (int i = 0; i < parts.length; i++) {
                center[i] = Double.parseDouble(parts[i]);
            }
            centers.add(center);
        }
        br.close();
    }

    @Override
    public void map(LongWritable key, Text value, Context context) throws IOException, InterruptedException {
        String[] parts = value.toString().split(",");
        double[] point = new double[parts.length - 1]; // ignore label
        for (int i = 0; i < point.length; i++) {
            point[i] = Double.parseDouble(parts[i]);
        }

        int closestCenter = 0;
        double minDist = Double.MAX_VALUE;

        for (int i = 0; i < centers.size(); i++) {
            double dist = 0;
            for (int j = 0; j < point.length; j++) {
                dist += Math.pow(point[j] - centers.get(i)[j], 2);
            }
            if (dist < minDist) {
                minDist = dist;
                closestCenter = i;
            }
        }

        context.write(new IntWritable(closestCenter), value);
    }
}